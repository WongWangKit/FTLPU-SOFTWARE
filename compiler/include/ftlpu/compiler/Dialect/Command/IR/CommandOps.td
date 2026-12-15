include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def CommandDialect : Dialect {
  let name = "ftlpu.command";
  let cppNamespace = "::ftlpu::compiler::command";
}

class FTLPU_Command_Op<string mnemonic, list<Trait> traits = []>
    : Op<CommandDialect, mnemonic, traits>;

def NativeMxmProgramOp : FTLPU_Command_Op<"native_mxm_program", [MemoryEffects<[MemWrite]>]> {
  let summary = "Validated ProgramLoader image for the five queues of one native MXM";
  let arguments = (ins DenseI32ArrayAttr:$words);
  let assemblyFormat = "attr-dict";
}

def NativeVxmProgramOp : FTLPU_Command_Op<"native_vxm_program", [MemoryEffects<[MemWrite]>]> {
  let summary = "ProgramLoader image for the native resident VXM controller";
  let arguments = (ins DenseI32ArrayAttr:$words);
  let assemblyFormat = "attr-dict";
}

def BindingOp : FTLPU_Command_Op<"binding"> {
  let summary = "Runtime-visible tensor binding and physical MEM placement";
  let arguments = (ins I64Attr:$index, StrAttr:$access, StrAttr:$role,
      StrAttr:$name, I64Attr:$ready_cycle,
      StrAttr:$initializer, DictionaryAttr:$initializer_config,
      ArrayAttr:$shape, StrAttr:$element_type, I64Attr:$bytes,
      DictionaryAttr:$placement);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def TimelineOp : FTLPU_Command_Op<"timeline"> {
  let summary = "Named cycle interval retained in the executable";
  let arguments = (ins StrAttr:$name, I64Attr:$start, I64Attr:$end);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def WeightPageOp : FTLPU_Command_Op<"weight_page"> {
  let summary = "Runtime-visible residency interval for one logical weight page";
  let arguments = (ins I64Attr:$binding_index, I64Attr:$page_index,
      I64Attr:$bank, I64Attr:$ready_cycle, I64Attr:$release_cycle,
      OptionalAttr<BoolAttr>:$runtime_prefetch);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def MemOp : FTLPU_Command_Op<"mem", [MemoryEffects<[MemWrite]>]> {
  let summary = "Compressed command for one ICU MEM queue";
  let arguments = (ins I64Attr:$cycle, I64Attr:$queue, StrAttr:$opcode,
      I64Attr:$address, I64Attr:$packed_stream, I64Attr:$repeat_count,
      I64Attr:$repeat_interval, I64Attr:$address_stride,
      OptionalAttr<I64Attr>:$wave_count,
      OptionalAttr<I64Attr>:$wave_interval,
      OptionalAttr<I64Attr>:$wave_address_stride,
      OptionalAttr<I64Attr>:$address_binding,
      OptionalAttr<StrAttr>:$address_binding_access);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def MemBundleOp : FTLPU_Command_Op<"mem_bundle", [MemoryEffects<[MemWrite]>]> {
  let summary = "One logical MEM transfer issued to several physical queues";
  let arguments = (ins ArrayAttr:$cycles, ArrayAttr:$queues,
      StrAttr:$opcode, ArrayAttr:$addresses, ArrayAttr:$packed_streams,
      I64Attr:$repeat_count, I64Attr:$repeat_interval,
      I64Attr:$address_stride,
      OptionalAttr<I64Attr>:$wave_count,
      OptionalAttr<I64Attr>:$wave_interval,
      OptionalAttr<I64Attr>:$wave_address_stride,
      OptionalAttr<I64Attr>:$address_binding,
      OptionalAttr<StrAttr>:$address_binding_access);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def MxmOp : FTLPU_Command_Op<"mxm", [MemoryEffects<[MemWrite]>]> {
  let summary = "Compressed command for one ICU MXM queue";
  let arguments = (ins I64Attr:$cycle, I64Attr:$queue, StrAttr:$opcode,
      I64Attr:$weight_buffer, I64Attr:$weight_column, I64Attr:$activation_stream_base,
      I64Attr:$output_stream_base, I64Attr:$repeat_count,
      I64Attr:$repeat_interval, I64Attr:$accumulator_address,
        I64Attr:$accumulator_row_stride, StrAttr:$accumulator_destination,
        BoolAttr:$accumulator_clear,
        OptionalAttr<StrAttr>:$data_format,
        OptionalAttr<StrAttr>:$accumulator_output_format,
      OptionalAttr<StrAttr>:$weight_load_mode,
      OptionalAttr<I64Attr>:$weight_inner_column,
      OptionalAttr<StrAttr>:$weight_input_mode,
      OptionalAttr<I64Attr>:$weight_stream_base,
        OptionalAttr<StrAttr>:$is_mode,
        OptionalAttr<I64Attr>:$wave_count,
        OptionalAttr<I64Attr>:$wave_interval,
        OptionalAttr<I64Attr>:$wave_weight_column_stride,
        OptionalAttr<I64Attr>:$wave_accumulator_address_stride,
        OptionalAttr<I64Attr>:$group_count,
        OptionalAttr<I64Attr>:$group_interval);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def MxmDequantOp : FTLPU_Command_Op<"mxm_dequant",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Compressed scale command for one ICU MXM dequant queue";
  let arguments = (ins I64Attr:$cycle, I64Attr:$queue, F32Attr:$scale,
      I64Attr:$repeat_count, I64Attr:$repeat_interval,
      OptionalAttr<I64Attr>:$scale_binding,
      OptionalAttr<I64Attr>:$wave_count,
      OptionalAttr<I64Attr>:$wave_interval);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def VxmOp : FTLPU_Command_Op<"vxm", [MemoryEffects<[MemWrite]>]> {
    let summary = "Sequential VXM configuration with a contiguous FU repeat count";
    let arguments = (ins I64Attr:$cycle, I64Attr:$queue, StrAttr:$opcode,
        OptionalAttr<I64Attr>:$chain_depth,
        StrAttr:$lhs_kind, I64Attr:$lhs_index, F32Attr:$lhs_immediate,
      OptionalAttr<StrAttr>:$lhs_stream_source,
      OptionalAttr<BoolAttr>:$lhs_stream_tap,
      StrAttr:$rhs_kind, I64Attr:$rhs_index, F32Attr:$rhs_immediate,
      OptionalAttr<StrAttr>:$rhs_stream_source,
      OptionalAttr<BoolAttr>:$rhs_stream_tap,
      StrAttr:$cast_target, I64Attr:$output_stream,
      I64Attr:$repeat_count, I64Attr:$repeat_interval,
      StrAttr:$input_hemisphere, StrAttr:$output_hemisphere,
      OptionalAttr<I64Attr>:$scale_binding,
      OptionalAttr<BoolAttr>:$accumulator_reset,
      OptionalAttr<BoolAttr>:$accumulator_write,
      OptionalAttr<BoolAttr>:$accumulator_emit,
      OptionalAttr<BoolAttr>:$accumulator_reset_first,
      OptionalAttr<BoolAttr>:$accumulator_emit_last,
      OptionalAttr<BoolAttr>:$local_scalar_write);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def SxmOp : FTLPU_Command_Op<"sxm", [MemoryEffects<[MemWrite]>]> {
  let summary = "Variable-payload command for one ICU SXM queue";
  let arguments = (ins I64Attr:$cycle, I64Attr:$hemisphere, StrAttr:$opcode,
      ArrayAttr:$source_streams, ArrayAttr:$destination_streams,
      ArrayAttr:$permute_map, StrAttr:$weight_layout,
      OptionalAttr<I64Attr>:$output_row,
      OptionalAttr<I64Attr>:$input_row,
      OptionalAttr<I64Attr>:$output_tile,
      OptionalAttr<I64Attr>:$repeat_count,
      OptionalAttr<I64Attr>:$repeat_interval);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

// Direct compiler domain lowering produces semantic Macro templates. Physical
// packed framing is linked after address relocation; no intermediate loop ISA.
def MacroOp : FTLPU_Command_Op<"macro", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins I64Attr:$cycle, I64Attr:$queue, I64Attr:$kind,
      I64Attr:$instruction_kind, ArrayAttr:$words, ArrayAttr:$payload,
      OptionalAttr<I64Attr>:$address_binding, OptionalAttr<StrAttr>:$address_binding_access,
      OptionalAttr<I64Attr>:$scale_binding);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}
