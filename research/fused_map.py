"""BF16 joint projection with a fused receiver KV epilogue. Inference only."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, B, C, S, G, O, N, D: tl.constexpr, H: tl.constexpr,
             NORM: tl.constexpr, EPS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # One tile owns an entire 128-wide KV head, so normalization is local.
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    kv = tl.program_id(2)
    col = head * 128 + tl.arange(0, 128)
    acc = tl.zeros((BM,128),tl.float32)
    for t in range(D // BK):
        k = t * BK + tl.arange(0,BK)
        x = tl.load(X + row[:,None]*D + k[None,:],row[:,None]<N,0.)
        w = tl.load(W + (kv*D+k[:,None])*H + col[None,:])
        acc = tl.dot(x,w,acc)
    acc += tl.load(B + kv*H + col)[None,:].to(tl.float32)
    if kv == 0:
        if NORM:
            inv = tl.rsqrt(tl.sum(acc*acc,axis=1)/128. + EPS)
            acc = acc * inv[:,None] * tl.load(G + tl.arange(0,128))[None,:].to(tl.float32)
        # HF rotate_half pairs dimension i with i+64.
        left,right = tl.split(tl.permute(tl.reshape(acc,(BM,2,64)),(0,2,1)))
        rot = tl.reshape(tl.permute(tl.join(-right,left),(0,2,1)),(BM,128))
        pos = row[:,None]*128 + tl.arange(0,128)[None,:]
        cos = tl.load(C+pos,row[:,None]<N,0.).to(tl.float32)
        sin = tl.load(S+pos,row[:,None]<N,0.).to(tl.float32)
        acc = acc*cos + rot*sin
    tl.store(O + (kv*N + row[:,None])*H + col[None,:],acc,row[:,None]<N)


def project(x, w, bias, cos, sin, norm=None, eps=1e-6, *, fused=True):
    """Return [2, tokens, kv_heads, 128] with receiver RoPE applied to K."""
    n,d=x.shape
    h=w.shape[-1]
    if (w.shape!=(2,d,h) or bias.shape!=(2,1,h) or h%128 or d%64
            or cos.shape!=(n,128) or sin.shape!=(n,128)
            or (norm is not None and norm.shape!=(128,)) or min(n,d,h)<=0):
        raise ValueError('Invalid projection geometry')
    if w.dtype!=torch.bfloat16 or x.dtype!=torch.bfloat16:
        raise ValueError('Expected BF16 inputs')
    gain = norm if norm is not None else bias
    if any(t.device!=x.device or not t.is_contiguous() for t in (x,w,bias,cos,sin,gain)):
        raise ValueError('Expected contiguous tensors on one device')
    if not fused:
        streams = [torch.mm(x,mat,out_dtype=torch.float32) if x.is_cuda
                   else x.float() @ mat.float() for mat in w]
        key,value=(torch.stack(streams)+bias.float()).reshape(2,n,-1,128)
        if norm is not None:
            key = key*torch.rsqrt(key.square().mean(-1,keepdim=True)+eps)*norm.float()
        left,right=key.chunk(2,dim=-1)
        key = key*cos.float()[:,None]+torch.cat((-right,left),dim=-1)*sin.float()[:,None]
        return torch.stack((key,value)).bfloat16()
    if not x.is_cuda:
        raise ValueError('The Triton kernel requires CUDA')
    out=x.new_empty((2,n,h//128,128))
    with torch.cuda.device(x.device):
        _project[(triton.cdiv(n,64),h//128,2)](x,w,bias,cos,sin,gain,out,n,d,h,
                                              norm is not None,eps,64,64,num_warps=4,num_stages=3)
    return out
