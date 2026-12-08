"""Check migration of the pooled field's learned primitives on tied and sparse evidence."""
import unittest

import numpy as np
import torch

import train


class FieldTests(unittest.TestCase):
    def test_metric_residual_is_in_bank_units(self):
        memory = train.JointMemory()
        with torch.no_grad():
            memory.scale.fill_(.005)
            memory.transform.mul_(8.)
        feature = torch.zeros(2,128)
        displacement = torch.ones_like(feature,requires_grad=True)
        result = memory.coordinates(feature,displacement)
        torch.testing.assert_close(result,displacement.double())
        result.sum().backward()
        torch.testing.assert_close(displacement.grad,torch.ones_like(displacement))

    def test_order_state_inherits_mixed_pool_and_preserves_constant_after_updates(self):
        model = train.FunctionPreservingATG(8,3)
        with torch.no_grad():
            model.neighborhood[0].mean_shift.fill_(.2)
            model.extension_readout.order_mix[0].fill_(.3)
            model.extension_readout.order_logits[0].copy_(torch.linspace(-1,1,9))
        pool = train.RankAttention()
        pool.inherit(model)
        x = torch.tensor([0.,1.,2.,2.,4.,5.,5.,7.,8.],dtype=torch.float64)
        neighbors = np.array([[j for j in range(9) if j!=i] for i in range(9)])
        valid = np.arange(8)[None,:] < np.arange(9)[:,None]
        for j in range(2):
            expected = model.neighborhood[j](x,neighbors,valid,maximum=bool(j),order_weights=model.extension_readout.order(j))
            torch.testing.assert_close(pool(j,x,neighbors,valid),expected)
        with torch.no_grad():
            pool.weights.add_(torch.linspace(-1,1,9))
        torch.testing.assert_close(pool(0,torch.ones_like(x),neighbors,valid),torch.ones_like(x))

    def test_dense_interaction_preserves_diagonal_readout_and_unlocks_cross_terms(self):
        base = train.MarginalReadout()
        x = torch.arange(15,dtype=torch.float32).reshape(5,3)/10
        z = torch.nn.functional.pad(x,(2,1))
        expected = x + base.output(base.features(z)).diagonal(dim1=1,dim2=2)[:,:3]
        model = train.EvidenceInteraction(base)
        actual = model(x)
        torch.testing.assert_close(actual,expected)
        actual[:,0].sum().backward()
        self.assertGreater(model.input.weight.grad[:model.hidden_width,1:].abs().sum().item(),0)

    def test_template_distribution_matches_direct_quadratics_and_propagates_gradients(self):
        query = torch.tensor([[.2,.7],[-.4,.1]],dtype=torch.float64,requires_grad=True)
        bank = torch.tensor([[.8,.5],[-.4,.05],[.1,-.4]],dtype=torch.float64,requires_grad=True)
        basis = torch.tensor([[0.,-1.],[1.,0.]],dtype=torch.float64)
        axes = torch.tensor([[2.,.5],[.25,4.],[1.,1.]],dtype=torch.float64)
        module = train.TemplateDistribution(basis,axes,.3)
        delta = (query[:,None]-bank) @ basis
        cost = (delta.square()*axes).sum(2)
        expected = -.6*torch.log(torch.exp(-cost/.6).mean(1))
        actual = module(query,bank)
        torch.testing.assert_close(actual,expected,rtol=1.e-12,atol=1.e-12)
        actual.sum().backward()
        for value in (bank,query,module.log_precision,module.log_variance):
            self.assertTrue(value.grad.isfinite().all())
            self.assertGreater(float(value.grad.norm()),0.)
