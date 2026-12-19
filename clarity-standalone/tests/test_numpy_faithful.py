import unittest
import numpy as np

from clarity.numpy_backend import GaussianActorCritic
from clarity.numpy_backend.faithful import FaithfulPPO,NativeBatch,continuous_batch,device_batch


class FaithfulTests(unittest.TestCase):
    def test_motor_variance_epsilon_gradient(self):
        rng=np.random.default_rng(0)
        p=GaussianActorCritic(2,hidden_sizes=(3,),initial_std=.03,dtype='float64')
        backend=FaithfulPPO(p,family='motor',gamma=.9999,lam=.9999,epochs=5,minibatch_size=1000,
                            clip=.1,entropy=0.,value_weight=.5,max_grad_norm=.5,adam_epsilon=1e-5,target_kl=.02)
        obs=rng.normal(size=(5,2));mean,scale,values=backend.distribution(obs)
        actions=mean+rng.normal(size=mean.shape)*.02
        logp=backend.log_prob(actions,mean,scale)
        batch=NativeBatch(obs,actions,logp,np.array([1.,-1.,2.,-.3,.7]),values.copy(),np.ones(5))
        _,grad,_=backend.loss_and_gradients(batch,np.arange(5))
        previous=p.log_std[0]
        p.log_std[0]=previous+1e-6;plus=backend.loss_and_gradients(batch,np.arange(5))[0]
        p.log_std[0]=previous-1e-6;minus=backend.loss_and_gradients(batch,np.arange(5))[0]
        p.log_std[0]=previous
        self.assertAlmostEqual(grad['log_std'][0],(plus-minus)/2e-6,places=8)

    def test_continuous_padding_does_not_enter_normalization(self):
        def ep(rewards):
            n=len(rewards)
            return dict(observations=[[0.]]*n,actions=[[0.]]*n,log_prob=[0.]*n,
                        rewards=rewards,values=[0.]*n,dones=[False]*(n-1)+[True])
        b=continuous_batch([ep([1.,2.]),ep([30.])],1.,1.,'none',True)
        np.testing.assert_array_equal(b.returns,[3.,2.,30.,0.])
        np.testing.assert_array_equal(b.mask,[1.,1.,1.,0.])

    def test_device_float32_targets_preserve_original_recursion(self):
        ep=dict(observations=[[0.],[0.]],latents=[0.,0.],log_probs=[0.,0.],
                rewards=[1.,2.],values=[.25,.5],dones=[False,True])
        b=device_batch([ep],1.,1.)
        self.assertEqual(b.returns.dtype,np.dtype('float32'))
        np.testing.assert_array_equal(b.returns,[3.,2.])


if __name__=='__main__':unittest.main()
