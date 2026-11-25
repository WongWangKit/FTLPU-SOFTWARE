// One LPU32 word has a 5-bit row address and a 5-bit spatial lane index.
// Local T8 exchanges the low three row/lane bits. Between passes reorder
// whole words (write addresses) and spatial lanes (vector Permute's map).
// After three passes the original row and lane indices have exchanged places.
void emitLocalBankTranspose(mlir::DictionaryAttr source, mlir::DictionaryAttr destination,
                            I sourceWord, I destWord, I liveRows, I planes) {
  constexpr I width=32, lanes=8, sl=4;
  // Every distinct bank slot needs a fresh raw template. Bound the steady
  // descriptor rate by the ICU decoder as well as the FU capture interval.
  // Allow the run/template prefixes, template decode, record/delta and
  // admission, plus payload windows and a full-width schedule delta.
  const auto descriptorPeriod=[](bool transpose) -> I {
    constexpr I window=ftlpu::hw::kIcuMacroDecodeWindowBits;
    return 6+(ftlpu::isa::sxm_macro_native_bits(transpose)+window-1)/window+(64+window-1)/window;
  };
  const I capturePeriod=descriptorPeriod(true);
  const I permutePeriod=std::max<I>(sl,descriptorPeriod(false));
  using BitOrder=std::array<unsigned,5>;
  // Order specifies which old bit supplies each new bit, low bit first.
  const std::array<BitOrder,3> timeOrder{{{3,0,1,2,4},{0,1,4,2,3},{0,1,4,3,2}}};
  const std::array<BitOrder,3> laneOrder{{{0,1,3,2,4},{1,2,4,0,3},{0,1,4,3,2}}};
  auto sourceIndex=[](I dest,const BitOrder& order) {
    I source=0;
    for (unsigned i=0;i<order.size();++i) source|=((dest>>i)&1)<<order[i];
    return source;
  };
  // Two consecutive 32-word tiles share one planar scratch binding. Reserve
  // it across the graph so a later static upload cannot alias it at startup.
  const Key scratchKey{-17,0};
  if (!live.count(scratchKey)) {
    last[scratchKey]=I(planner.nodes.size())+1;
    allocate(scratchKey,Tensor{{2*width,width},"bf16"},"both",1,{}, {source,destination});
  }
  const auto scratch=live.at(scratchKey);
  const auto sh=text(source,"hemisphere"), dh=text(destination,"hemisphere");
  for (I base=0;base<planes;base+=2) {
    for (I pass=0;pass<3;++pass) {
      const auto input=pass==0?source:scratch, output=pass==2?destination:scratch;
      const I srcBase=field(input,"base_row")+(pass==0?sourceWord:(pass-1)*width);
      const I dstBase=field(output,"base_row")+(pass==2?destWord:pass*width);
      V map(width), address(width);
      for (I pos=0;pos<width;++pos) {
        map[pos]=sourceIndex(pos,laneOrder[pass]);
        address[sourceIndex(pos,timeOrder[pass])]=pos;
      }
      for (I block=0;block<width;block+=lanes) {
        const I capture=s.cursor+s.target.streams().mem_boundary_register_columns+2;
        const I drain=capture+(lanes-1)*capturePeriod+sl;
        I end=drain+(2*lanes-1)*permutePeriod+3*sl;
        for (I side=0;side<2;++side) {
          const std::string hemi=side?"west":"east";
          if (sh!="both" && sh!=hemi) continue;
          if (sh=="both" && dh!="both" && dh!=hemi) continue;
          const bool cross=pass==2 && dh!="both" && dh!=hemi;
          const auto from=s.change(input,J{{"hemisphere",hemi}});
          const auto to=s.change(output,J{{"hemisphere",cross?dh:hemi}});
          const I sr=16+2*side, dst=36+2*side;
          for (I byte=0;byte<2;++byte) {
            const I plane=byte+(pass==0?base:0);
            const auto rd=*s.target.transport_latency(fc::target::StreamEndpoint::Mem,
                fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,slices(input)[plane]);
            s.mem(capture-rd,from,plane,"read",srcBase+block,sr+byte,{lanes,1,1},{1,0,0},{capturePeriod,1,1});
          }
          for (I row=0;row<lanes;++row) {
            s.emit("sxm",J{{"cycle",capture+row*capturePeriod},{"hemisphere",side},{"opcode","transpose"},
                {"source_streams",s.array({sr,sr+1})},{"destination_streams",s.array(range(2*lanes,32))},
                {"input_row",row},{"permute_map",s.array(range(width))},{"weight_layout","local_8x8"}});
          }
          for (I row=0;row<lanes;++row) for (I byte=0;byte<2;++byte) {
            const I slot=2*row+byte, issue=drain+permutePeriod*slot;
            s.emit("sxm",J{{"cycle",issue},{"hemisphere",side},{"opcode","permute"},
                {"source_streams",s.array(V{})},{"destination_streams",s.array({dst+byte})},
                {"input_row",slot},{"permute_map",s.array(map)},{"weight_layout","local_8x8"}});
            const I out=address[block+row];
            if (pass==2 && out>=liveRows) continue;
            const I plane=byte+(pass==2?base:0);
            const I wr=cross ? *s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                fc::target::StreamEndpoint::VxmInput,fc::target::StreamDirection::West,0)
                +1+slices(output)[plane]/s.target.streams().mem_slices_per_register_group :
                *s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,slices(output)[plane]);
            s.mem(issue+2*sl+wr,to,plane,"write",dstBase+out,(cross?dst-32:dst)+byte);
            end=std::max(end,issue+2*sl+wr+sl);
          }
        }
        s.cursor=end;
      }
    }
  }
  if(sh!="both" && dh=="both") {
    auto words=range(liveRows,destWord);
    s.copy(s.change(destination,J{{"hemisphere",sh}}),
           s.change(destination,J{{"hemisphere",sh=="west"?"east":"west"}}),words,words);
  }
  s.emit("timeline",J{{"name","imem.drain.local_bank_transpose"},{"start",s.cursor-1},{"end",s.cursor}});
}
