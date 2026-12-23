include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def StreamDialect : Dialect {
  let name = "ftlpu.stream";
  let cppNamespace = "::ftlpu::compiler::stream";
}

class FTLPU_Stream_Op<string mnemonic, list<Trait> traits = []>
    : Op<StreamDialect, mnemonic, traits>;

def RouteOp : FTLPU_Stream_Op<"route"> {
  let summary = "Route a logical tensor between LPU endpoints";
  let arguments = (ins AnyRankedTensor:$input,
                       I64Attr:$stream_base,
                       I64Attr:$stream_count,
                       I64Attr:$register_id,
                       StrAttr:$direction,
                       StrAttr:$source,
                       StrAttr:$destination,
                       I64Attr:$source_unit_id,
                       I64Attr:$destination_unit_id,
                       DictionaryAttr:$address,
                       DictionaryAttr:$placement,
                       I64Attr:$bytes,
                       I64Attr:$transport_latency);
  let results = (outs AnyRankedTensor:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input,
                   "int64_t":$stream_base, "int64_t":$stream_count,
                   "int64_t":$register_id,
                   "::mlir::StringAttr":$direction,
                   "::mlir::StringAttr":$source,
                   "::mlir::StringAttr":$destination,
                   "int64_t":$source_unit_id,
                   "int64_t":$destination_unit_id,
                   "::mlir::DictionaryAttr":$address,
                   "::mlir::DictionaryAttr":$placement,
                   "int64_t":$bytes, "int64_t":$transport_latency), [{
      $_state.addOperands(input);
      $_state.addTypes(input.getType());
      $_state.addAttribute("stream_base", $_builder.getI64IntegerAttr(stream_base));
      $_state.addAttribute("stream_count", $_builder.getI64IntegerAttr(stream_count));
      $_state.addAttribute("register_id", $_builder.getI64IntegerAttr(register_id));
      $_state.addAttribute("direction", direction);
      $_state.addAttribute("source", source);
      $_state.addAttribute("destination", destination);
      $_state.addAttribute("source_unit_id", $_builder.getI64IntegerAttr(source_unit_id));
      $_state.addAttribute("destination_unit_id", $_builder.getI64IntegerAttr(destination_unit_id));
      $_state.addAttribute("address", address);
      $_state.addAttribute("placement", placement);
      $_state.addAttribute("bytes", $_builder.getI64IntegerAttr(bytes));
      $_state.addAttribute("transport_latency", $_builder.getI64IntegerAttr(transport_latency));
    }]>
  ];
  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

def MxmOp : FTLPU_Stream_Op<"mxm", [Pure]> {
  let summary = "MXM operation connected to routed tensor operands";
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
                       I64Attr:$m, I64Attr:$n, I64Attr:$k,
                       I64Attr:$unit_id, I64Attr:$weight_buffer,
                       OptionalAttr<DictionaryAttr>:$config,
                       OptionalAttr<DictionaryAttr>:$memory_plan,
                       OptionalAttr<DenseI64ArrayAttr>:$ports);
  let results = (outs AnyRankedTensor:$result);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$lhs, "::mlir::Value":$rhs,
                   "::mlir::Type":$result_type, "int64_t":$m,
                   "int64_t":$n, "int64_t":$k, "int64_t":$unit_id,
                   "int64_t":$weight_buffer), [{
      $_state.addOperands({lhs, rhs});
      $_state.addTypes(result_type);
      $_state.addAttribute("m", $_builder.getI64IntegerAttr(m));
      $_state.addAttribute("n", $_builder.getI64IntegerAttr(n));
      $_state.addAttribute("k", $_builder.getI64IntegerAttr(k));
      $_state.addAttribute("unit_id", $_builder.getI64IntegerAttr(unit_id));
      $_state.addAttribute("weight_buffer", $_builder.getI64IntegerAttr(weight_buffer));
    }]>
  ];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def RegionOp : FTLPU_Stream_Op<"region", [SingleBlock, NoTerminator]> {
  let summary = "Physically bound tile, dataflow operands and its native operator implementation";
  let arguments = (ins Variadic<AnyRankedTensor>:$sources, StrAttr:$tile_name, StrAttr:$implementation,
                       ArrayAttr:$input_ports, ArrayAttr:$output_ports, ArrayAttr:$scratch, ArrayAttr:$routes);
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region AnyRegion:$body);
}

def WriteOp : FTLPU_Stream_Op<"write"> {
  let summary = "Public result, its physical readout and whether it needs a gather";
  let arguments = (ins Variadic<AnyRankedTensor>:$sources, DictionaryAttr:$view, I64Attr:$index,
                       DictionaryAttr:$export_placement, DenseI64ArrayAttr:$export_shape,
                       BoolAttr:$requires_gather);
  let results = (outs AnyRankedTensor:$value);
}

def VxmOp : FTLPU_Stream_Op<"vxm", []> {
  let summary = "Generic scalar-broadcast vector arithmetic and row reduction";
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
      StrAttr:$kind, BoolAttr:$use_immediate, F32Attr:$immediate,
      BoolAttr:$reduce);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";

}


// A sequence carries memory dependencies in program order, including
// loop-carried state. Offsets and strides are in words, never in cycles.
def SequenceOp : FTLPU_Stream_Op<"sequence", [SingleBlock, NoTerminator]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$sources,
      ArrayAttr:$inputs, ArrayAttr:$outputs);
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region AnyRegion:$body);
}
def StepOp : FTLPU_Stream_Op<"step"> {
  let arguments = (ins I64Attr:$opcode, DictionaryAttr:$lhs, DictionaryAttr:$rhs,
      DictionaryAttr:$output, I64Attr:$rows, BoolAttr:$reduce, F32Attr:$immediate,
      I64Attr:$lut, BoolAttr:$maximum, DenseI64ArrayAttr:$ports);
}
