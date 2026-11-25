// Five independent byte vectors in ordinary planar MEM. For each
// destination lane d, read source (5*d+7)%32. LPU32 east group 12 -> SXM
// is 2 cycles. First output is issue+8, then 14 cycles to MEM group 0.
module {
  func.func @vector_permute(%input: tensor<5x32xi8>) {
    %src = ftlpu.schedule.binding %input {access = "input", bytes = 160 : i64, index = 0 : i64, name = "input0", placement = {address_stride = 1 : i64, bank = 0 : i64, base_row = 100 : i64, hemisphere = "east", instruction_count = 5 : i64, kind = "vector", slices = [48]}, role = "activation"} : (tensor<5x32xi8>) -> tensor<5x32xi8>
    %dst = ftlpu.schedule.binding {access = "output", bytes = 160 : i64, index = 0 : i64, name = "output0", placement = {address_stride = 1 : i64, bank = 0 : i64, base_row = 200 : i64, hemisphere = "east", instruction_count = 5 : i64, kind = "vector", slices = [0]}, ready_cycle = 110 : i64, role = "result"} : () -> tensor<5x32xi8>
    ftlpu.schedule.mem_transfer {address = 100 : i64, address_stride = 1 : i64, bank = 0 : i64, cycle = 64 : i64, hemisphere = 0 : i64, opcode = "read", packed_stream = 16 : i64, repeat_count = 5 : i64, repeat_interval = 4 : i64, slice = 48 : i64}
    ftlpu.schedule.sxm {cycle = 66 : i64, destination_streams = [36], hemisphere = 0 : i64, opcode = "permute", permute_map = [7, 12, 17, 22, 27, 0, 5, 10, 15, 20, 25, 30, 3, 8, 13, 18, 23, 28, 1, 6, 11, 16, 21, 26, 31, 4, 9, 14, 19, 24, 29, 2], repeat_count = 5 : i64, repeat_interval = 4 : i64, source_streams = [16], weight_layout = "vector_columns"}
    ftlpu.schedule.mem_transfer {address = 200 : i64, address_stride = 1 : i64, bank = 0 : i64, cycle = 88 : i64, hemisphere = 0 : i64, opcode = "write", packed_stream = 36 : i64, repeat_count = 5 : i64, repeat_interval = 4 : i64, slice = 0 : i64}
    return
  }
}
