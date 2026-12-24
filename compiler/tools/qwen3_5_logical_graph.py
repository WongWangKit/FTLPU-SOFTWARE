"""Qwen3.5 equations and tensor views; hardware planning belongs to C++."""
import json
from pathlib import Path
import numpy as np
from kernel_test_fixture import VectorGraph
from import_hf_decoder_layer import bf16
from tensor_geometry import Value
from common_kernel_graph import l2_norm_source, rms_norm_source, tensor_type


class LogicalGraph:
    type = staticmethod(tensor_type)
    def __init__(self):
        self.nodes = []
        self.attention_stages = {}

    def run(self, name, source, inputs, outputs, **kwargs):
        node = len(self.nodes)
        self.nodes.append(dict(name=name, source=source, inputs=inputs, outputs=outputs))
        return [Value(node, i, tuple(shape), dtype, np.arange(np.prod(shape), dtype=np.int64))
                for i, (shape, dtype) in enumerate(outputs)]

    def project(self, name, value, weight, scale):
        m, k = value.shape
        n = weight.shape[0]
        a, w, o = self.type((m,k),'bf16'), self.type((k,n),'i8'), self.type((m,n),'bf16')
        source = f'''module {{ func.func @stage(%a: {a}, %w: {w}) -> {o} {{
          %o = "ftlpu.kernel.matmul"(%a, %w) {{m = {m} : i64, n = {n} : i64,
          k = {k} : i64, unit = "MXM", rhs_scale = {float(scale):.9e} : f32}} : ({a}, {w}) -> {o}
          return %o : {o}
        }} }}'''
        return self.run(name, source, [(value,'bf16'),(weight.T.copy(),'i8')], [((m,n),'bf16')])[0]

    def norm(self, name, x, gamma, epsilon, mean=True, scale=1):
        if mean and scale == 1:
            return self.run(name, rms_norm_source(x.shape,epsilon),
                [(x,'bf16'),(bf16(np.asarray(gamma).reshape(-1)),'bf16')],[(x.shape,'bf16')])[0]
        if not mean and np.all(np.asarray(gamma) == 1):
            return self.run(name, l2_norm_source(x.shape, epsilon, scale),
                [(x,'bf16')],[(x.shape,'bf16')])[0]
        graph = VectorGraph(self,name,[(x,'bf16'),(np.asarray(gamma).reshape(1,-1),'f32')])
        return graph.finish(graph.norm(0,1,epsilon,mean,scale))

    def truncate_bf16(self, name, value):
        """Explicit truncating FP32 high-plane view, without arithmetic."""
        src, dst = self.type(value.shape, 'f32'), self.type(value.shape, 'bf16')
        indices = ','.join(map(str, range(int(np.prod(value.shape)))))
        source = f'''module {{ func.func @stage(%x: {src}) -> {dst} {{
          %o = "ftlpu.kernel.indexed_view"(%x) {{sources = array<i64: {','.join(['0']*int(np.prod(value.shape)))}>,
            indices = array<i64: {indices}>, truncate_bf16}} : ({src}) -> {dst}
          return %o : {dst}
        }} }}'''
        return self.run(name, source, [(value,'f32')], [(value.shape,'bf16')])[0]

    def conv(self, qkv, weight, **kwargs):
        a, w = self.type(qkv.shape,'bf16'), self.type(weight.shape,'bf16')
        source = f'''module {{ func.func @stage(%a: {a}, %w: {w}) -> {a} {{
          %o = ftlpu.kernel.depthwise_conv1d %a, %w {{kernel_size = 4 : i64,
          causal = true, activation = "silu"}} : ({a}, {w}) -> {a}
          return %o : {a}
        }} }}'''
        return self.run('conv1d_silu',source,[(qkv,'bf16'),(weight,'bf16')],[(qkv.shape,'bf16')])[0]

    def ffn(self, value, packed, scales):
        """Semantic FFN equations; the shared C++ matcher chooses its lowering."""
        m,k = value.shape
        n = packed['gate_proj'].shape[0]
        a,h,w,d = (self.type(s,t) for s,t in (
            ((m,k),'bf16'),((m,n),'bf16'),((k,n),'i8'),((n,k),'i8')))
        source = f'''module {{ func.func @stage(%x: {a}, %g: {w}, %u: {w}, %d: {d}) -> {a} {{
          %gate = "ftlpu.kernel.matmul"(%x, %g) {{m = {m} : i64, n = {n} : i64, k = {k} : i64,
            unit = "MXM", rhs_scale = {scales['gate_proj']:.9e} : f32}} : ({a}, {w}) -> {h}
          %up = "ftlpu.kernel.matmul"(%x, %u) {{m = {m} : i64, n = {n} : i64, k = {k} : i64,
            unit = "MXM", rhs_scale = {scales['up_proj']:.9e} : f32}} : ({a}, {w}) -> {h}
          %silu = "ftlpu.kernel.swish"(%gate) : ({h}) -> {h}
          %hidden = "ftlpu.kernel.elementwise"(%silu, %up) {{kind = "multiply"}} : ({h}, {h}) -> {h}
          %down = "ftlpu.kernel.matmul"(%hidden, %d) {{m = {m} : i64, n = {k} : i64, k = {n} : i64,
            unit = "MXM", rhs_scale = {scales['down_proj']:.9e} : f32}} : ({h}, {d}) -> {a}
          return %down : {a}
        }} }}'''
        return self.run('ffn',source,[(value,'bf16')]+[
            (packed[name].T.copy(),'i8') for name in ('gate_proj','up_proj','down_proj')],
            [(value.shape,'bf16')])[0]

    def vector_tiles(self, name, inputs, build):
        graph = VectorGraph(self,name,inputs)
        return graph.finish(build(graph))

    def gates(self, value, packed, scales, dt_bias, a_log, *, bf16_outputs=False):
        """Logical beta and log-decay; hardware expansion belongs to C++."""
        b = self.project('in_proj_b', value, packed['in_proj_b'], scales['in_proj_b'])
        a = self.project('in_proj_a', value, packed['in_proj_a'], scales['in_proj_a'])
        # A_log is immutable checkpoint data. Fold its transform once; this
        # never evaluates an activation or a runtime intermediate on the host.
        negative_a = -np.exp(np.asarray(a_log, dtype=np.float32))
        constant_type = 'bf16' if bf16_outputs else 'f32'
        graph = VectorGraph(self, 'delta_gates', [(b, 'bf16'), (a, 'bf16'),
            (np.asarray(dt_bias, dtype=np.float32).reshape(1, -1), constant_type),
            (negative_a.reshape(1, -1), constant_type)])
        beta = graph.add(0, kind='sigmoid', immediate=0)
        biased = graph.add(1, 2, kind='add')
        softplus = graph.add(biased, kind='softplus', immediate=0)
        g = graph.add(softplus, 3, dtype='bf16' if bf16_outputs else 'f32')
        if bf16_outputs:
            beta = graph.add(beta, kind='cast', immediate=0, dtype='bf16')
        return graph.finish((beta, g))

    def delta(self, q, k, v, decay, beta, state, c, *, state_dtype='f32'):
        qt, vt, dt, st = self.type(q.shape,'bf16'), self.type(v.shape,'bf16'), self.type(decay.shape,state_dtype), self.type(state.shape,state_dtype)
        source = f'''module {{ func.func @stage(%q: {qt}, %k: {qt}, %v: {vt},
          %d: {dt}, %b: {dt}, %s: {st}) -> ({vt}, {st}) {{
          %o, %s1 = ftlpu.kernel.gated_delta_rule %q, %k, %v, %d, %b, %s {{heads = {c.num_value_heads} : i64,
          key_dim = {c.key_head_dim} : i64, value_dim = {c.value_head_dim} : i64}} : ({qt}, {qt}, {vt}, {dt}, {dt}, {st}) -> ({vt}, {st})
          return %o, %s1 : {vt}, {st}
        }} }}'''
        return self.run('delta_rule',source,[(q,'bf16'),(k,'bf16'),(v,'bf16'),
            (decay,state_dtype),(beta,state_dtype),(state,state_dtype)],[(v.shape,'bf16'),(state.shape,state_dtype)])

    def write(self, directory, finals):
        directory = Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        constants, identities = [], {}
        def edge(value, dtype):
            if isinstance(value,Value):
                return dict(shape=list(value.shape),dtype=dtype,segments=[
                    dict(node=int(key[0]),output=int(key[1]),indices=indices.tolist(),positions=positions.tolist())
                    for key,indices,positions in value.segments()])
            identity = (id(value),dtype)
            if identity not in identities:
                index = len(constants)
                identities[identity] = index
                path = directory/f'constant{index}.bin'
                if dtype == 'bf16':
                    (bf16(value).view(np.uint32)>>16).astype('<u2').tofile(path)
                else:
                    np.asarray(value).astype('<f4' if dtype=='f32' else 'i1').tofile(path)
                constants.append(dict(shape=list(value.shape),dtype=dtype,file=str(path.resolve())))
            return dict(constant=identities[identity],shape=list(value.shape),dtype=dtype)
        nodes = [dict(name=node['name'],kernel=node['source'],
            inputs=[edge(v,d) for v,d in node['inputs']],
            outputs=[dict(shape=list(s),dtype=d) for s,d in node['outputs']]) for node in self.nodes]
        result = dict(format='ftlpu.logical-kernel-graph.v1',nodes=nodes,
                      outputs=[edge(v,v.dtype) for v in finals],constants=constants)
        path = directory/'decoder_layer.graph.json'
        path.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8')
        return path

    def decode_projections(self, x, weights, packed, scales, c, *, normalize_input=True, histories=None):
        """One row per independent request; all projections share the batch GEMM."""
        n = self.norm('input_norm', x, bf16(1+weights.input_norm), c.rms_norm_eps) if normalize_input else x
        qkv = self.project('in_proj_qkv', n, packed['in_proj_qkv'], scales['in_proj_qkv'])
        mixed, windows = [], []
        if histories is not None:
            if len(histories) != x.shape[0]:
                raise ValueError('Expected one independent Conv cache per request')
            for request, history in enumerate(histories):
                ty = self.type(history.shape, 'bf16')
                source = f'''module {{ func.func @stage(%x: {ty}) -> {ty} {{
                  %y = ftlpu.kernel.reshape %x : ({ty}) -> {ty}
                  return %y : {ty}
                }} }}'''
                cached = self.run('conv_cache_view', source, [(history,'bf16')],
                                  [(history.shape,'bf16')])[0]
                window = Value.concatenate([cached[-(c.conv_kernel_size-1):], qkv[request:request+1]])
                mixed.append(self.conv(window, weights.conv1d)[-1:])
                windows.append(window)
        z = self.project('in_proj_z', n, packed['in_proj_z'], scales['in_proj_z'])
        beta, logdecay = self.gates(n, packed, scales, weights.dt_bias, weights.a_log)
        decay = self.vector_tiles('delta_decay', [(logdecay, 'f32')],
            lambda g: g.add(0, kind='exp', immediate=0))
        return (*mixed, *windows, z, beta, decay) if histories is not None else (qkv, z, beta, decay)

    def decode_output(self, core, z, weights, packed, scales, c):
        """Normalize each request/head, then one batch-wide output projection."""
        normalized = self.norm('delta_output_norm', core.reshape(-1,c.value_head_dim),
            weights.delta_norm,c.rms_norm_eps).reshape(core.shape)
        def apply_gate(graph):
            gate=graph.add(1,graph.sigmoid(1),dtype='bf16')
            return graph.add(0,gate,dtype='bf16')
        gated=self.vector_tiles('delta_output_gate',[(normalized,'bf16'),(z,'bf16')],apply_gate)
        return self.project('out_proj',gated,packed['out_proj'],scales['out_proj'])

    def decode_mixer(self, qkv, beta, decay, history, state, weights, c):
        """Single independent state update, with no projections or host math."""
        def argument(name, value, dtype):
            t = self.type(value.shape, dtype)
            source = f'''module {{ func.func @stage(%x: {t}) -> {t} {{
              %y = ftlpu.kernel.reshape %x : ({t}) -> {t}
              return %y : {t}
            }} }}'''
            return self.run(name,source,[(value,dtype)],[(value.shape,dtype)])[0]
        projected = argument('decode_qkv',qkv,'bf16')
        cached = argument('decode_history',history,'bf16')
        window = Value.concatenate([cached[-(c.conv_kernel_size-1):],projected])
        mixed = self.conv(window,weights.conv1d)[-1:]
        q = mixed[:,:c.key_width].reshape(-1,c.num_key_heads,c.key_head_dim).repeat(
            c.num_value_heads//c.num_key_heads,1).reshape(-1,c.key_head_dim)
        k = mixed[:,c.key_width:2*c.key_width].reshape(-1,c.num_key_heads,c.key_head_dim).repeat(
            c.num_value_heads//c.num_key_heads,1).reshape(-1,c.key_head_dim)
        q = self.norm('query_l2',q,np.ones(c.key_head_dim,np.float32),1e-6,False,
            1/np.sqrt(c.key_head_dim)).reshape(1,-1)
        k = self.norm('key_l2',k,np.ones(c.key_head_dim,np.float32),1e-6,False).reshape(1,-1)
        core, updated = self.delta(q,k,mixed[:,2*c.key_width:],decay,beta,
            state.reshape(c.num_value_heads*c.key_head_dim,c.value_head_dim),c)
        return core, updated, window

    def decode_mixer_wide(self, qkv, beta, decay, history, state, z, weights, c, *, mixed_input=False):
        """Independent decode equations using the shared streaming state primitive.

        State ABI is [head,value,key], retaining the native matrix layout in DDR.
        No projection, physical layout conversion, or host activation math here.
        """
        def argument(name, value, dtype):
            t = self.type(value.shape, dtype)
            source = f'''module {{ func.func @stage(%x: {t}) -> {t} {{
              %y = ftlpu.kernel.reshape %x : ({t}) -> {t}
              return %y : {t}
            }} }}'''
            return self.run(name,source,[(value,dtype)],[(value.shape,dtype)])[0]
        if mixed_input:
            mixed = argument('decode_mixed', qkv, 'bf16')
        else:
            projected = argument('decode_qkv',qkv,'bf16')
            cached = argument('conv_cache_view',history,'bf16')
            window = Value.concatenate([cached[-(c.conv_kernel_size-1):], projected])
            mixed = self.conv(window,weights.conv1d)[-1:]
        q = self.norm('query_l2',mixed[:,:c.key_width].reshape(-1,c.key_head_dim),
            np.ones(c.key_head_dim),1e-6,False,1/np.sqrt(c.key_head_dim))
        k = self.norm('key_l2',mixed[:,c.key_width:2*c.key_width].reshape(-1,c.key_head_dim),
            np.ones(c.key_head_dim),1e-6,False)
        q = q.repeat(c.num_value_heads//c.num_key_heads,axis=0)
        k = k.repeat(c.num_value_heads//c.num_key_heads,axis=0)
        v = mixed[:,2*c.key_width:].reshape(c.num_value_heads,c.value_head_dim)
        mt,dt,kt,vt,pt = (self.type(shape,dtype) for shape,dtype in (
            (state.shape,'f32'),(decay.shape,'f32'),(k.shape,'bf16'),
            (v.shape,'bf16'),((c.num_value_heads,c.value_head_dim),'f32')))
        source = f'''module {{ func.func @stage(%s: {mt}, %d: {dt}, %k: {kt},
            %v: {vt}, %b: {dt}, %q: {kt}) -> ({mt}, {pt}, {pt}, {mt}, {pt}) {{
          %scaled, %p, %delta, %updated, %y = ftlpu.kernel.scaled_matvec %s, %d, %k
              epilogue(%v, %b, %q) : ({mt}, {dt}, {kt}, {vt}, {dt}, {kt}) -> ({mt}, {pt}, {pt}, {mt}, {pt})
          return %scaled, %p, %delta, %updated, %y : {mt}, {pt}, {pt}, {mt}, {pt}
        }} }}'''
        results = self.run('state_decay_ks',source,
            [(state,'f32'),(decay,'f32'),(k,'bf16'),(v,'bf16'),(beta,'f32'),(q,'bf16')],
            [(state.shape,'f32'),((c.num_value_heads,c.value_head_dim),'f32'),
             ((c.num_value_heads,c.value_head_dim),'f32'),(state.shape,'f32'),
             ((c.num_value_heads,c.value_head_dim),'f32')])
        readout = self.truncate_bf16('readout_bf16_view',results[4])
        normalized = self.norm('delta_output_norm',readout,weights.delta_norm,c.rms_norm_eps)
        def gate(g):
            return g.add(0,g.add(1,g.sigmoid(1)),dtype='bf16')
        gated = self.vector_tiles('delta_output_gate',
            [(normalized,'bf16'),(z.reshape(normalized.shape),'bf16')],gate)
        finals = gated.reshape(1,c.value_width), results[3]
        return finals if mixed_input else (*finals, window)

    def attention_inputs(self,x,weights,packed,scales,c,conv_state=None):
        project=lambda name,value:self.project(name,value,packed[name],scales[name])
        n=self.norm('input_norm',x,bf16(1+weights.input_norm),c.rms_norm_eps)
        qkv=project('in_proj_qkv',n)
        if conv_state is None:
            mixed=self.conv(qkv,weights.conv1d)
            next_conv=qkv[-c.conv_kernel_size:]
        else:
            history=np.asarray(conv_state,dtype=np.float32)
            if history.shape != (c.conv_kernel_size,c.conv_width):
                raise ValueError('Conv cache must be [kernel_size, channels]')
            t=self.type(history.shape,'bf16')
            source=f'''module {{ func.func @stage(%h: {t}) -> {t} {{
              %o = ftlpu.kernel.reshape %h : ({t}) -> {t}
              return %o : {t}
            }} }}'''
            cached=self.run('conv_cache_view',source,[(history,'bf16')],[(history.shape,'bf16')])[0]
            window=Value.concatenate([cached[-(c.conv_kernel_size-1):],qkv])
            mixed=self.conv(window,weights.conv1d)[-x.shape[0]:]
            next_conv=window[-c.conv_kernel_size:]
        q,k,v=self.normalize_qkv(mixed,c)
        z=project('in_proj_z',n)
        beta,logdecay=self.gates(n,packed,scales,weights.dt_bias,weights.a_log)
        decay=self.vector_tiles('delta_decay',[(logdecay,'f32')],
            lambda g:g.add(0,kind='exp',immediate=0))
        self.attention_stages=dict(normalized_input=n,qkv=qkv,conv=mixed,q=q,k=k,v=v,
            beta=beta,decay=decay)
        return (q,k,v,decay,beta),z,next_conv

    def normalize_qkv(self,mixed,c):
        q=mixed[:,:c.key_width].reshape(-1,c.num_key_heads,c.key_head_dim).repeat(c.num_value_heads//c.num_key_heads,1).reshape(-1,c.key_head_dim)
        k=mixed[:,c.key_width:2*c.key_width].reshape(-1,c.num_key_heads,c.key_head_dim).repeat(c.num_value_heads//c.num_key_heads,1).reshape(-1,c.key_head_dim)
        v=mixed[:,2*c.key_width:]
        q=self.norm('query_l2',q,np.ones(c.key_head_dim,np.float32),1e-6,False,1/np.sqrt(c.key_head_dim)).reshape(mixed.shape[0],-1)
        k=self.norm('key_l2',k,np.ones(c.key_head_dim,np.float32),1e-6,False).reshape(mixed.shape[0],-1)
        return q,k,v

    def attention_output(self,core,z,weights,packed,scales,c):
        normalized=self.norm('delta_output_norm',core.reshape(-1,c.value_head_dim),
            weights.delta_norm,c.rms_norm_eps).reshape(core.shape)
        self.attention_stages.update(core=core,normalized_output=normalized)
        return self.delta_output_projection(normalized,z,packed,scales)

    def delta_output_projection(self,normalized,z,packed,scales):
        def apply_gate(graph):
            gate=graph.add(1,graph.sigmoid(1),dtype='bf16')
            return graph.add(0,gate,dtype='bf16')
        gated=self.vector_tiles('delta_output_gate',[(normalized,'bf16'),(z,'bf16')],apply_gate)
        self.attention_stages.update(z=z,gated=gated)
        return self.project('out_proj',gated,packed['out_proj'],scales['out_proj'])

    def attention(self,x,weights,packed,scales,c,initial_state=None,conv_state=None):
        inputs,z,next_conv=self.attention_inputs(x,weights,packed,scales,c,conv_state)
        state=np.zeros((c.num_value_heads*c.key_head_dim,c.value_head_dim),np.float32) if initial_state is None else np.asarray(initial_state,dtype=np.float32).reshape(c.num_value_heads*c.key_head_dim,c.value_head_dim)
        core,state=self.delta(*inputs,state,c)
        attention=self.attention_output(core,z,weights,packed,scales,c)
        return attention,state,next_conv

    def layer(self,x,weights,packed,scales,c,initial_state=None,conv_state=None):
        attention,state,conv_state=self.attention(x,weights,packed,scales,c,initial_state,conv_state)
        residual=self.vector_tiles('residual0',[(x,'bf16'),(attention,'bf16')],lambda g:g.add(0,1,kind='add',dtype='bf16'))
        ffn=self.norm('post_attention_norm',residual,bf16(1+weights.post_attention_norm),c.rms_norm_eps)
        down=self.ffn(ffn,packed,scales)
        output=self.vector_tiles('output',[(residual,'bf16'),(down,'bf16')],lambda g:g.add(0,1,kind='add',dtype='bf16'))
        return output,state,conv_state
