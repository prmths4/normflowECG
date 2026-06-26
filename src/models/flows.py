import normflows as nf
from src.models.blocks import *#Inv1x1Conv1D, AlternativeConvBlock, ConvConvTBlock, FullyConnectedConvBlock, SimpleConvBlock, SimpleMLP, BatchNormConvBlock, DoubleBatchNormConvBlock, SingleBatchNormConvBlock

def get_pmap(type,dim,ch):
    match type:
        case 'FullyConnectedConvBlock':
            return FullyConnectedConvBlock(dim)
        case 'SimpleConvBlock':
            return SimpleConvBlock(ch)
        case 'SimpleMLP':
            return SimpleMLP(dim)
        case 'ConvConvTBlock':
            return ConvConvTBlock(ch)
        case 'BatchNormConvBlock':
            return BatchNormConvBlock(ch)
        case 'AlternativeConvBlock':
            return AlternativeConvBlock()
        case 'DoubleBatchNormConvBlock':
            return DoubleBatchNormConvBlock(ch)
        case 'SingleBatchNormConvBlock':
            return SingleBatchNormConvBlock(ch)
        case 'SingleBatchNormFCCBlock':
            return SingleBatchNormFCCBlock(dim)
        case 'FullBatchNormFCCBlock':
            return FullBatchNormFCCBlock(dim)
        case 'WideConv':
            return WideConv(ch)
        case 'WideConvCond':
            return WideConvCond(ch)
        case 'WideBatchNormConv':
            return WideBatchNormConv(ch)
        case 'FCCCond':
            return FCCCond(dim)
        case 'FCCCondPool':
            return FCCCond(dim, pooling=True)
        case _:
            raise NotImplementedError

def get_block(type,pmap,mode):
    match type:
        case 'AffineCouplingBlock':
            return nf.flows.AffineCouplingBlock(pmap,split_mode=mode)
        case 'ConditionalAffineCouplingBlock':
            return ConditionalAffineCouplingBlock(pmap,split_mode=mode)
        case _:
            raise NotImplementedError

def get_perm(type,dim):
    match type:
        case 'Permute':
            return nf.flows.Permute(dim[0]*dim[1],mode="swap")
        case 'Inv1x1Conv1D':
            return Inv1x1Conv1D(dim[0])
        case 'InvertibleAffine':
            return nf.flows.InvertibleAffine(dim[1])
        case _:
            raise NotImplementedError

def get_split_param(split_mode, n):
    ch = 12
    match split_mode:
        case 'channel':
            return split_mode, ch//2
        case 'checkerboard':
            return split_mode, ch
        case 'alternating':
            return ('channel',ch//2) if n%2==0 else ('checkerboard',ch)
        case _:
            raise NotImplementedError

class CondNormFlow(nf.ConditionalNormalizingFlow):
    def __init__(self, dim, n_main, main_type, main_pmap, n_fin, fin_type, fin_pmap, perm_type, trainable=False, split_mode='channel'):
        base = nf.distributions.base.DiagGaussian(dim, trainable=trainable)
        flows = []

        for f in range(n_fin):
            mode,ch = get_split_param(split_mode,f)#('channel',6) if f%2==0 else ('checkerboard',12)
            param_map = get_pmap(main_pmap,dim,ch)
            flows.append(get_block(main_type,param_map,mode))
            flows.append(get_perm(perm_type,dim))
            flows.append(ActNorm(dim)) 

        for f in range(n_main):
            mode,ch = get_split_param(split_mode,f) #('channel',6) if f%2==0 else ('checkerboard',12)
            param_map = get_pmap(fin_pmap,dim,ch)
            flows.append(get_block(fin_type,param_map,mode))
            flows.append(get_perm(perm_type,dim))
            flows.append(ActNorm(dim)) 


        super().__init__(base, flows)

class TestNormFlow(nf.NormalizingFlow):
    def __init__(self, dim, n_main, main_type, main_pmap, n_fin, fin_type, fin_pmap, perm_type, trainable=False):
        base = nf.distributions.base.DiagGaussian(dim, trainable=trainable)
        flows = []

        for f in range(n_main):
            mode = 'channel' if f%2==0 else 'checkerboard'
            ch = 6 if mode == 'channel' else 12
            param_map = get_pmap(main_pmap,dim,ch)
            flows.append(get_block(main_type,param_map, split_mode=mode))
            flows.append(get_perm(perm_type,dim))
            flows.append(nf.flows.ActNorm(dim)) 

        for f in range(n_fin):
            mode = 'channel' if f%2==0 else 'checkerboard'
            ch = 6 if mode == 'channel' else 12
            param_map = get_pmap(fin_pmap,dim,ch)
            flows.append(get_block(fin_type,param_map,split_mode=mode))
            flows.append(get_perm(perm_type,dim))
            flows.append(nf.flows.ActNorm(dim))
        super().__init__(base, flows)


class TestMultiscaleFlow(nf.MultiscaleFlow):
    def __init__(self, dim, n_lvl, n_main, main_type, main_pmap, perm_type, trainable=False):
        #base = nf.distributions.base.DiagGaussian(dim, trainable=trainable)
        q0 = []
        merges = []
        flows = []
        
        for i in range(n_lvl):
            flows_ = []
            if(i>0):
                latent_shape = (dim[0] * 2 ** (n_lvl - i), dim[1] // 2 ** (n_lvl - i))
                merges+=[nf.flows.Merge()]
            else:
                latent_shape = (dim[0] * 2 ** (n_lvl), dim[1] // 2 ** n_lvl)
            print(latent_shape)
            for f in range(n_main):
                mode = 'channel' if f%2==0 else 'checkerboard'
                ch = latent_shape[0]//2 if mode == 'channel' else latent_shape[0]
                #ch = 6 if mode == 'channel' else 12

                param_map = get_pmap(main_pmap,latent_shape,ch)
                flows_+=[get_block(main_type,param_map, split_mode=mode)]
                flows_+=[get_perm(perm_type,latent_shape)]
                flows_+=[nf.flows.ActNorm((ch,))]

            flows_+=[Squeeze1d()]
            flows += [flows_]
            
            q0.append(nf.distributions.DiagGaussian(latent_shape))
            
        super().__init__(q0, flows, merges)
        
        
class TestGlow(nf.MultiscaleFlow):
    def __init__(self, dim, n_lvl, n_main):
        n_div = 1
        print(dim)
        dim = (dim[0]*(n_div*2),dim[1]//(n_div*2))
        print(dim)
        #base = nf.distributions.base.DiagGaussian(dim, trainable=trainable)
        L = n_lvl
        K = n_main

        input_shape = (1, dim[0], dim[1])
        channels = 1
        hidden_channels = 256
        split_mode = 'channel'
        scale = True

        # Set up flows, distributions and merge operations
        q0 = []
        merges = []
        flows = []
        for i in range(L):
            flows_ = []
            for j in range(K):
                flows_ += [nf.flows.GlowBlock(channels * 2 ** (L + 1 - i), hidden_channels,
                                            split_mode=split_mode, scale=scale)]
            flows_ += [nf.flows.Squeeze()]
            flows += [flows_]
            if i > 0:
                merges += [nf.flows.Merge()]
                latent_shape = (input_shape[0] * 2 ** (L - i), input_shape[1] // 2 ** (L - i), 
                                input_shape[2] // 2 ** (L - i))
            else:
                latent_shape = (input_shape[0] * 2 ** (L + 1), input_shape[1] // 2 ** L, 
                                input_shape[2] // 2 ** L)
            q0 += [nf.distributions.DiagGaussian(latent_shape)]
        flows[-1] += [GlowAdapter(n_div)]
        super().__init__(q0, flows, merges)