// Legacy combined grid operator. H3 uses independent RMSNorm and RoPE.
Tensor lowerGridRotaryNorm(const std::string &name, const Tensor &x, const Tensor &gamma,
                           float epsilon, I head, llvm::ArrayRef<int64_t> grid, double theta) {
  if (!supportsPlanarRmsNorm())
    throw std::runtime_error("grid rotation requires an even FIFO width and 16-ALU fixed-port VXM");
  const I pairs = head / 2, spatial = pairs / 3;
  return lowerRmsNormTiles(name, x, gamma, epsilon, "f32", false, [&](Node &n, I first, I live, I word) {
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
    n.rotaryEpilogueHeadDim = head;
    n.inputs.push_back(join(deltaConstant({2 * head, word}, table),
                            name + ".phase" + std::to_string(first), true));
  });
}
