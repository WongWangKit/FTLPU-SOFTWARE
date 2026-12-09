include "mlir/IR/OpBase.td"

def PlanDialect : Dialect {
  let name = "ftlpu.plan";
  let cppNamespace = "::ftlpu::compiler::plan";
}

class FTLPU_Plan_Op<string mnemonic> : Op<PlanDialect, mnemonic>;

def PlanRegionOp : FTLPU_Plan_Op<"region"> {
  let summary = "Selected group of Kernel operations in emission order";
  let arguments = (ins I64Attr:$id, StrAttr:$strategy, DenseI64ArrayAttr:$members);
  let hasVerifier = 1;
}

def PlanBufferOp : FTLPU_Plan_Op<"buffer"> {
  let summary = "Symbolic storage for one region of a producer result";
  let arguments = (ins StrAttr:$producer, I64Attr:$output, StrAttr:$layout, StrAttr:$hemisphere);
  let results = (outs AnyRankedTensor:$buffer);
  let hasVerifier = 1;
}

def PlanHandoffOp : FTLPU_Plan_Op<"handoff"> {
  let summary = "A consumer port or public output using a symbolic buffer region";
  let arguments = (ins AnyRankedTensor:$buffer, StrAttr:$consumer, I64Attr:$input, StrAttr:$kind, StrAttr:$reason, DictionaryAttr:$view, DictionaryAttr:$ports);
  let hasVerifier = 1;
}
