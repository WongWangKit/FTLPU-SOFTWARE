"""Legacy LogicalGraph fixture, with no compiler or runtime driver."""


class VectorGraph:
    """Builds Kernel SSA; intermediate values are never evaluated by Python."""
    def __init__(self, stages, name, inputs):
        self.stages, self.name, self.inputs = stages, name, inputs
        self.values = [(tuple(value.shape), dtype) for value, dtype in inputs]
        self.lines = []

    def add(self, lhs, rhs=None, kind="multiply", immediate=None, dtype="f32", reduce=False):
        rhs = lhs if rhs is None else rhs
        shape, _ = self.values[lhs]
        outshape = (shape[0], 1) if reduce else shape
        result = len(self.values)
        types = self.stages.type
        a = types(*self.values[lhs])
        b = types(*self.values[rhs])
        o = types(outshape, dtype)
        self.lines.append(f'%v{result} = ftlpu.kernel.vector_alu %v{lhs}, %v{rhs} {{kind = "{kind}", '
            f'use_immediate = {str(immediate is not None).lower()}, immediate = {float(immediate or 0):.9e} : f32, '
            f'reduce = {str(reduce).lower()}}} : ({a}, {b}) -> {o}')
        self.values.append((outshape, dtype))
        return result

    def sigmoid(self, value):
        neg = self.add(value, kind="negate", immediate=0)
        exp = self.add(neg, kind="exp", immediate=0)
        one_plus = self.add(exp, kind="add", immediate=1)
        return self.add(one_plus, kind="reciprocal", immediate=0)

    def norm(self, value, gamma, epsilon, mean=True, scale=1):
        squared = self.add(value, value, reduce=True)
        if mean:
            squared = self.add(squared, immediate=1 / self.values[value][0][1])
        eps = self.add(squared, kind="add", immediate=epsilon)
        inverse = self.add(eps, kind="rsqrt", immediate=0)
        if scale != 1:
            inverse = self.add(inverse, immediate=scale)
        normalized = self.add(value, inverse)
        return self.add(normalized, gamma, dtype="bf16")

    def softplus(self, value):
        neg = self.add(value, kind="negate", immediate=0)
        absolute = self.add(value, neg, kind="max")
        negative = self.add(absolute, kind="negate", immediate=0)
        exp = self.add(negative, kind="exp", immediate=0)
        denominator = self.add(exp, kind="add", immediate=2)
        inverse = self.add(denominator, kind="reciprocal", immediate=0)
        t = self.add(exp, inverse)
        square = self.add(t, t)
        polynomial = self.add(square, immediate=1 / 11)
        polynomial = self.add(polynomial, kind="add", immediate=1 / 9)
        for degree in (7, 5, 3, 1):
            polynomial = self.add(polynomial, square)
            polynomial = self.add(polynomial, kind="add", immediate=1 / degree)
        correction = self.add(polynomial, t)
        correction = self.add(correction, immediate=2)
        positive = self.add(value, kind="max", immediate=0)
        return self.add(positive, correction, kind="add")

    def finish(self, result):
        outputs = result if isinstance(result, tuple) else (result,)
        types = self.stages.type
        arguments = ", ".join(f"%v{i}: {types(*item)}" for i, item in enumerate(self.values[:len(self.inputs)]))
        result_types = ", ".join(types(*self.values[i]) for i in outputs)
        signature = result_types if len(outputs) == 1 else f"({result_types})"
        body = "\n    ".join(self.lines)
        returned = ", ".join(f"%v{i}" for i in outputs)
        source = f"module {{ func.func @stage({arguments}) -> {signature} {{\n    {body}\n    return {returned} : {result_types}\n}} }}"
        values = self.stages.run(self.name, source, self.inputs, [self.values[i] for i in outputs])
        return values if isinstance(result, tuple) else values[0]
