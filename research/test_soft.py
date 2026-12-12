import unittest

import torch

from research.adaptive_repair import choose, structured_spans
from research.fused_map import project
from research.soft_alignment import CrossAlign, neighborhoods, scores, attention_loss


class SoftTests(unittest.TestCase):
    def test_alignment_groups_and_gradients(self):
        torch.manual_seed(2)
        src = [(0,1),(1,4),(4,6),(6,9)]
        dst = [(0,2),(2,6),(6,7),(7,9)]
        layout = neighborhoods(src,dst,'cpu')
        net = CrossAlign(5,7,4)
        values = torch.randn(4,5)
        a = net(values,torch.randn(4,7),layout)
        torch.testing.assert_close(a.weights.sum(-1),torch.ones(4))
        self.assertTrue((a.weights[~layout[1]]==0).all())
        y = a.pool(values)
        torch.testing.assert_close(y,(values[a.index]*a.weights[...,None]).sum(1))
        self.assertFalse(torch.equal(y[2],y[3]))
        y.square().sum().backward()
        for parameter in net.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()),0)

    def test_repeated_offsets_survive(self):
        layout = neighborhoods([(0,3),(0,3),(3,4)],[(0,3),(3,4)],'cpu')
        torch.testing.assert_close(layout[2][0],torch.tensor([0.,.5,.5,0.]))
        with self.assertRaises(ValueError):
            neighborhoods([(0,1)],[(0,2)],'cpu')

    def test_teacher_attention(self):
        q,k,v = torch.randn(3,4,8),torch.randn(13,2,8),torch.randn(13,2,8)
        ref = torch.einsum('thd,nhd->htn',q,k.repeat_interleave(2,dim=1))
        ref = ref.reshape(2,2,3,13).transpose(1,2).reshape(2,6,13)
        torch.testing.assert_close(scores(q,k),ref)
        kl,ctx=attention_loss(q,k,v,k,v)
        self.assertLess(abs(float(kl)),1e-6)
        self.assertLess(float(ctx),1e-6)
        bad=k.flip(0).requires_grad_()
        kl,ctx=attention_loss(q,k,v,bad,v)
        (kl+ctx).backward()
        self.assertGreater(float(bad.grad.norm()),0.)

    def test_router(self):
        peak = torch.zeros(1024)
        peak[377]=1.
        risk = torch.ones_like(peak)*.25
        self.assertEqual(choose(torch.ones_like(peak)/1024,risk,[]).reason,'diffuse')
        self.assertEqual(choose(peak,risk,[],0).stop,0)
        decision=choose(peak,risk,[],96)
        self.assertEqual(decision.reason,'attention')
        self.assertTrue(decision.start<=377<decision.stop)
        self.assertLessEqual(decision.stop-decision.start,96)
        a=choose(peak,risk,[(1000,1024)])
        self.assertEqual(a.stop,1024)
        self.assertLessEqual(a.stop-a.start,192)
        self.assertEqual(choose(peak,risk,[(0,200)]).stop,0)
        text='code-555 code-555 twice0'
        offsets=[(i,i+1) for i in range(len(text))]
        self.assertEqual(structured_spans(text,text,offsets),[(18,24)])

    def test_bf16_reference(self):
        x=torch.randn(7,64).bfloat16()
        w=torch.randn(2,64,128).bfloat16()
        b=torch.randn(2,1,128)
        c=torch.ones(7,128)
        out=project(x,w,b,c,torch.zeros_like(c),fused=False)
        torch.testing.assert_close(out[:,:,0],(x.float()@w.float()+b).bfloat16())
        with self.assertRaises(ValueError):
            project(x,w,b,c[:6],c,fused=False)
