// Split a packed producer row into independent normalization rows. The first
// FIFO puts features in MEM addresses, where even a head crossing a word
// boundary is a contiguous address range. The second puts each head in the
// low lanes of its own word, preserving the input token order.
Tensor unpackNormRows(const std::string &name, const Tensor &x) {
  if (x.external() || x.refs.empty()) return {};
  const auto first = x.refs.front();
  const auto &source = nodes[first.node].outputs[first.output];
  const I channels = x.shape[1], word = target.memory().bytes_per_word;
  if (x.dtype != "bf16" || source.shape.size() != 2 ||
      channels <= 0 || channels >= word || source.shape[1] <= channels ||
      source.shape[1] % channels || x.size() % source.shape[1])
    return {};
  const I width=source.shape[1], tokens=x.size()/width;
  // An upstream cast can split its SRAM allocation by token rows. Preserve
  // these references so each FIFO capture reads the actual owning tile.
  for (I row=0;row<tokens;++row) {
    const auto base=x.refs[row*width];
    const auto &owner=nodes[base.node].outputs[base.output];
    if (owner.dtype!=x.dtype || owner.shape.size()!=2 || owner.shape[1]!=width ||
        base.index<0 || base.index%width || base.index+width>owner.size()) return {};
    for (I c=0;c<width;++c) {
      const auto ref=x.refs[row*width+c];
      if (ref.node!=base.node || ref.output!=base.output || ref.index!=base.index+c)
        return {};
    }
  }
  auto matrix=x;
  matrix.shape={tokens,width};
  const I heads = width / channels;
  std::vector<Tensor> stripes;
  for (I t = 0; t < tokens; t += word) {
    const I rows = std::min(word, tokens - t);
    const auto prefix = name + ".unpack" + std::to_string(t);
    auto tokenRows = sliceRows(matrix, t, rows);
    // Heads with the same starting lane need the same crop after a FIFO
    // transpose. Capture (token,head) pairs together, including the second
    // source word when a head straddles the word boundary.
    std::map<I,V> byLane;
    for (I h=0;h<heads;++h) byLane[h*channels%word].push_back(h);
    I captures=0;
    for (const auto &[lane,group]:byLane)
      captures+=((rows*I(group.size())+word-1)/word)*(2+(lane+channels>word));
    if (captures<heads+(width+word-1)/word) {
      std::vector<Tensor> ordered(rows*heads);
      for (const auto &[lane,group]:byLane) {
        const I groupSize=I(group.size()), count=rows*groupSize;
        for (I start=0;start<count;start+=word) {
          const I live=std::min(word,count-start);
          const auto label=prefix+".lane"+std::to_string(lane)+"."+std::to_string(start);
          std::vector<Tensor> pieces;
          for (I offset=0;offset<channels;) {
            const I first=(lane+offset)%word;
            const I size=std::min(channels-offset,word-first);
            std::vector<Tensor> capture;
            for (I i=start;i<start+live;++i) {
              const I head=group[i%groupSize], column=head*channels+offset-first;
              capture.push_back(sliceColumns(sliceRows(tokenRows,i/groupSize,1),column,first+size));
            }
            auto features=planarGatherTranspose(label+".part"+std::to_string(offset),
                                                concat(capture),live,false);
            pieces.push_back(sliceRows(features,first,size));
            offset+=size;
          }
          auto packed=planarGatherTranspose(label+".heads",concat(pieces),word,false);
          for (I i=start;i<start+live;++i)
            ordered[(i/groupSize)*heads+group[i%groupSize]]=sliceRows(packed,i-start,1);
        }
      }
      stripes.push_back(concat(ordered));
      continue;
    }
    std::vector<Tensor> blocks;
    for (I c = 0; c < width; c += word) {
      auto part = sliceColumns(tokenRows, c, std::min(word, width - c));
      blocks.push_back(planarGatherTranspose(prefix + ".features" + std::to_string(c),
                                            std::move(part), rows, false));
    }
    const auto features = concat(blocks);
    std::vector<Tensor> headRows;
    for (I h = 0; h < heads; ++h) {
      auto part = sliceRows(features, h * channels, channels);
      headRows.push_back(planarGatherTranspose(prefix + ".head" + std::to_string(h),
                                               std::move(part), word, false));
    }
    auto stripe = concat(headRows, 1);
    stripe.shape = {rows * heads, word};
    stripes.push_back(std::move(stripe));
  }
  return concat(stripes);
}

// Split the sequence at the physical FIFO width. A normalization node keeps
// every channel page for its token tile, including the final partial word.
Tensor lowerGridRotaryNorm(const std::string &name, const Tensor &x,
                           const Tensor &gamma, float epsilon, I head,
                           llvm::ArrayRef<int64_t> grid, double theta) {
  if (!gamma.external())
    throw std::runtime_error("grid RMSNorm requires immutable gamma");
  const I rows = x.shape[0], cols = x.shape[1],
          word = target.memory().bytes_per_word;
  if (word % 2 || target.streams().streams_per_direction != 32 ||
      target.throughput().vxm_alus != 16)
    throw std::runtime_error(
        "grid rotation requires an even FIFO width and 16-ALU fixed-port VXM");
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.sxm_wide", mlir::BoolAttr::get(&context, true));
  policies = attrs.getDictionary(&context);
  const I pairs = head / 2, spatial = pairs / 3;
  const I padded = (cols + word - 1) / word * word;
  std::vector<float> values(padded, 0.f);
  std::memcpy(values.data(), gamma.data.data(), 4 * cols);
  auto gain = join(deltaConstant({1, padded}, values), name + ".gain", true);
  const auto unpacked = unpackNormRows(name, x);
  std::vector<Tensor> tiles;
  for (I first = 0; first < rows; first += word) {
    const I live = std::min(word, rows - first);
    // A phase row supplies one pair term for every token lane. Store one
    // head's coefficients. Every head reuses them in both hemispheres.
    std::vector<float> table(2 * head * word);
    for (I p = 0; p < pairs; ++p) {
      const I axis = p < pairs - 2 * spatial ? 0 : p < pairs - spatial ? 1 : 2;
      const I axisPairs = axis ? spatial : pairs - 2 * spatial;
      const I index = axis == 0   ? p
                      : axis == 1 ? p - (pairs - 2 * spatial)
                                  : p - (pairs - spatial);
      const double frequency = std::pow(theta,
                                        -double(index) / axisPairs);
      for (I t = 0; t < live; ++t) {
        const I token = first + t;
        const I coordinate = axis == 0   ? token / (grid[1] * grid[2])
                             : axis == 1 ? token / grid[2] % grid[1]
                                         : token % grid[2];
        const double angle = coordinate * frequency;
        table[(4 * p) * word + t] = table[(4 * p + 3) * word + t] =
            float(std::cos(angle));
        table[(4 * p + 1) * word + t] = -float(std::sin(angle));
        table[(4 * p + 2) * word + t] = float(std::sin(angle));
      }
    }
    auto input = sliceRows(x, first, live);
    if (!unpacked.shape.empty()) {
      auto page = join(sliceRows(unpacked, first, live),
                       name + ".rows" + std::to_string(first));
      input = sliceColumns(page, 0, cols);
    } else if (input.external()) {
      std::vector<Tensor> pages;
      for (I c = 0; c < cols; c += word) {
        auto page = join(sliceColumns(input, c, word, true),
                         name + ".input" + std::to_string(first) + "." +
                             std::to_string(c));
        pages.push_back(sliceColumns(page, 0, std::min(word, cols - c)));
      }
      input = concat(pages, 1);
    }
    Node n;
    n.name = name + ".token" + std::to_string(first);
    n.gridHeadDim = head;
    n.gridNormEpsilon = epsilon;
    n.inputs = {std::move(input)};
    if (head)
      n.inputs.push_back(join(deltaConstant({2 * head, word}, table),
                              name + ".phase" + std::to_string(first), true));
    n.inputs.push_back(gain);
    std::vector<Tensor> columns;
    for (I c = 0; c < cols; c += word) {
      n.outputs.push_back(output(nodes.size(), c / word, {live, word}, "f32"));
      columns.push_back(
          sliceColumns(n.outputs.back(), 0, std::min(word, cols - c)));
    }
    nodes.push_back(std::move(n));
    tiles.push_back(concat(columns, 1));
  }
  return concat(tiles);
}
