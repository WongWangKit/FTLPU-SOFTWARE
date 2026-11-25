// Split the sequence at the physical FIFO width. A normalization node keeps
// every channel page for its token tile, including the final partial word.
Tensor lowerGridRotaryNorm(const std::string &name, const Tensor &x,
                           const Tensor &gamma, float epsilon, I head,
                           llvm::ArrayRef<int64_t> grid, double theta) {
  if (x.external() || !gamma.external())
    throw std::runtime_error(
        "grid RMSNorm requires a planar producer and immutable gamma");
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
    Node n;
    n.name = name + ".token" + std::to_string(first);
    n.gridHeadDim = head;
    n.gridNormEpsilon = epsilon;
    n.inputs = {sliceRows(x, first, live)};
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
