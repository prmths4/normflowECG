import normflows as nf
from src.models.blocks import *#Inv1x1Conv1D, AlternativeConvBlock, ConvConvTBlock, FullyConnectedConvBlock, SimpleConvBlock, SimpleMLP, BatchNormConvBlock, DoubleBatchNormConvBlock, SingleBatchNormConvBlock

def get_pmap(type,dim,mode):
    match type:
        case 'FullyConnectedConvBlock':
            return FullyConnectedConvBlock(dim)
        case 'SimpleConvBlock':
            return SimpleConvBlock(mode)
        case 'SimpleMLP':
            return SimpleMLP(dim)
        case 'ConvConvTBlock':
            return ConvConvTBlock(mode)
        case 'BatchNormConvBlock':
            return BatchNormConvBlock(mode)
        case 'AlternativeConvBlock':
            return AlternativeConvBlock()
        case 'DoubleBatchNormConvBlock':
            return DoubleBatchNormConvBlock(mode)
        case 'SingleBatchNormConvBlock':
            return SingleBatchNormConvBlock(mode)
        case 'SingleBatchNormFCCBlock':
            return SingleBatchNormFCCBlock(dim)
        case 'FullBatchNormFCCBlock':
            return FullBatchNormFCCBlock(dim)
        case _:
            raise NotImplementedError

def get_block(type,pmap,**kwargs):
    match type:
        case 'AffineCouplingBlock':
            return nf.flows.AffineCouplingBlock(pmap,**kwargs)
        case _:
            raise NotImplementedError

def get_perm(type,dim):
    match type:
        case 'Permute':
            return nf.flows.Permute(dim[0]*dim[1],mode="swap")
        case 'Inv1x1Conv1D':
            return Inv1x1Conv1D(dim[0])
        case _:
            raise NotImplementedError

class TestNormFlow(nf.NormalizingFlow):
    def __init__(self, dim, n_main, main_type, main_pmap, n_fin, fin_type, fin_pmap, perm_type, trainable=False):
        base = nf.distributions.base.DiagGaussian(dim, trainable=trainable)
        flows = []
        for f in range(n_main):
            mode = 'channel' if f%2==0 else 'checkerboard'
            param_map = get_pmap(main_pmap,dim,mode)#SimpleMLP(dim)#AlternativeConvBlock(mode=mode)
            flows.append(get_block(main_type,param_map, split_mode=mode))
            flows.append(get_perm(perm_type,dim))
            flows.append(nf.flows.ActNorm(dim)) #actnorm requires a bigger batch size in order to work poperly

        for f in range(n_fin):
            param_map = get_pmap(fin_pmap,dim,mode)
            mode = 'channel' if f%2==0 else 'checkerboard'
            flows.append(get_block(fin_type,param_map,split_mode=mode))
            flows.append(get_perm(perm_type,dim))
            flows.append(nf.flows.ActNorm(dim)) #actnorm requires a bigger batch size in order to work poperly
        super().__init__(base, flows)
