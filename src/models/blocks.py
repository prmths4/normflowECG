import torch
import numpy as np
from torch import nn
import normflows as nf

class GlowAdapter(nf.flows.base.Flow):
    def __init__(self):
        super().__init__()
    def forward(self,z):
        log_det = 0
        z=z.squeeze()
        return z,log_det
    def inverse(self,z):
        log_det = 0
        z=z.unsqueeze(1)
        return z,log_det

class GlowAdapterV2(nf.flows.base.Flow):
    def __init__(self,n_div=2):
        super().__init__()
        self.chunk_size = n_div * 2
    def forward(self,z):
        log_det = 0
        z=z.squeeze()
        B,C_,L_ = z.shape
        L = L_*self.chunk_size
        C = C_//self.chunk_size
        z = z.reshape(B,C,self.chunk_size,L_).transpose(2,3)
        z = z.reshape(B,C,L)
        print(z.shape)
        return z,log_det
    def inverse(self,z):
        log_det = 0
        B,C,L = z.shape
        L_ = L//self.chunk_size
        C_ = C*self.chunk_size
        z = z.view(B,C,L_, self.chunk_size).transpose(2,3)
        z = z.reshape(B,C_,L_)
        z=z.unsqueeze(1)
        print(z.shape)
        return z,log_det

class Squeeze1d(nf.flows.base.Flow):
    def __init__(self):
        super().__init__()
    def forward(self, z):
        s = z.size()
        log_det = z.new_zeros(s[0])
        #a = z.view(s[0], s[1]//2, 2*s[2]) #
        z = z.view(s[0], s[1]//2,2,s[2])
        z = z.permute(0,1,3,2).contiguous()
        z = z.view(s[0],s[1]//2,s[2]*2)

        #assert torch.equal(a,z)
        return z, log_det
    def inverse(self,z):
        s = z.size()
        log_det = z.new_zeros(s[0])
        #a = z.view(s[0],s[1]*2,s[2]//2)
        print(z.shape)
        z = z.view(*s[:2],s[2]//2,2)
        z = z.permute(0,1,3,2).contiguous()
        z = z.view(s[0],s[1]*2, s[2]//2)
        #assert torch.equal(a,z)
        return z, log_det


class Inv1x1Conv1D(nf.flows.base.Flow):
    def __init__(self, C):
        super().__init__()
        W = np.linalg.qr(np.random.randn(C, C))[0].astype(np.float32)
        self.W = torch.nn.Parameter(torch.from_numpy(W))  # (C, C)

    def forward(self, x, context=None):
        # x: (B, C, L)
        B, C, L = x.shape
        Wx = torch.matmul(x.permute(0, 2, 1), self.W.t()).permute(0, 2, 1)
        sign, logabsdet = torch.slogdet(self.W)
        assert (sign != 0).all()
        return Wx, L * logabsdet

    def inverse(self, z, context=None):
        B, C, L = z.shape
        Winv = torch.inverse(self.W)
        x = torch.matmul(z.permute(0, 2, 1), Winv.t()).permute(0, 2, 1)
        sign, logabsdet = torch.slogdet(self.W)
        return x, -L * logabsdet

class SimpleMLP(torch.nn.Module):
    def __init__(self,dim,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()
        self.fc1 = nn.LazyLinear(dim[0]*dim[1]*2)
        self.fc2 = nn.Linear(dim[0]*dim[1]*2, dim[0]*dim[1]*2)
        self.fc3 = nn.Linear(dim[0]*dim[1]*2, dim[0]*dim[1])
        self.f_act = f_act()
        self.f_out = f_out()
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self,x):
        bs,d0,d1 = x.shape
        x = x.flatten(start_dim=1)
        x = self.f_act(self.fc1(x))
        x = self.f_act(self.fc2(x))
        x = self.f_out(self.fc3(x))
        return x.reshape(bs,d0*2,d1)
        
class ConvConvTBlock(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU,f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.Conv1d(ch, 12, 3, stride=2)
        self.conv2 = nn.Conv1d(12,24, 3, stride=2)
        self.conv3 = nn.Conv1d(24,48, 3, stride=2)
        self.conv_t1 = nn.ConvTranspose1d(48,24,3,stride=2)
        if(ch==6):
            self.conv_t2 = nn.ConvTranspose1d(24,12,3,stride=2)
            self.conv_t3 = nn.ConvTranspose1d(12,ch*2,4,stride=2)
        elif(ch==12):
            self.conv_t2 = nn.ConvTranspose1d(24,12,4,stride=2)
            self.conv_t3 = nn.ConvTranspose1d(12,ch*2,6,stride=2)
        else:
            raise NotImplementedError

        self.f_act = f_act() # default ReLU()
        self.f_out = f_out() # default Tanh()

    def forward(self, x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_act(self.conv3(x))
        x = self.f_act(self.conv_t1(x))
        x = self.f_act(self.conv_t2(x))
        x = self.f_out(self.conv_t3(x))
        return x

class SimpleConvBlock(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.LazyConv1d(12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,24,3,padding=1)
        self.conv3 = nn.Conv1d(24,24,3,padding=1)
        self.conv4 = nn.Conv1d(24,ch*2,3,padding=1)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        #print(x.shape)
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_act(self.conv3(x))
        x = self.f_out(self.conv4(x))
        return x


class AlternativeConvBlock(torch.nn.Module):
    def __init__(self,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()
        self.conv1 = nn.Conv1d(1,3,3,padding=1)
        self.conv2 = nn.Conv1d(3,5,3,padding=1)
        self.conv3 = nn.Conv1d(5,3,3,padding=1)
        self.conv4 = nn.Conv1d(3,2,3,padding=1)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        bs,d0,d1 = x.shape
        x = x.reshape(bs*d0,1,d1) # from (b_size, leads, samples) to (b_size*leads,1,samples)
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_act(self.conv3(x))
        x = self.f_out(self.conv4(x))
        x = x.reshape(bs,d0*2,d1)
        return x
class FullyConnectedConvBlock(torch.nn.Module):
    def __init__(self, dim, f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()
    
        self.conv1 = nn.LazyConv1d(12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,12,3,padding=1)
        self.conv3 = nn.Conv1d(12,12,3,padding=1)
        self.fc1 = nn.LazyLinear(2*dim[0]*dim[1])
        self.fc2 = nn.Linear(2*dim[0]*dim[1], dim[0]*dim[1])
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    
    def forward(self,x):
        bs,d0,d1 = x.shape
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_act(self.conv3(x))
        x = x.flatten(start_dim=1)
        x = self.f_act(self.fc1(x))
        x = self.f_out(self.fc2(x))
        x = x.reshape(bs,d0*2,d1)
        return x
class SingleBatchNormConvBlock(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.LazyConv1d(12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,24,3,padding=1)
        self.bn = nn.LazyBatchNorm1d()
        self.conv3 = nn.Conv1d(24,24,3,padding=1)
        self.conv4 = nn.Conv1d(24,ch*2,3,padding=1)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.bn(self.conv2(x)))
        x = self.f_act(self.conv3(x))
        x = self.f_out(self.conv4(x))
        return x
    
class DoubleBatchNormConvBlock(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.Conv1d(ch,12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,24,3,padding=1)
        self.bn = nn.LazyBatchNorm1d()
        self.conv3 = nn.Conv1d(24,24,3,padding=1)
        self.bn2 = nn.LazyBatchNorm1d()
        self.conv4 = nn.Conv1d(24,ch*2,3,padding=1)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.bn(self.conv2(x)))
        x = self.f_act(self.bn2(self.conv3(x)))
        x = self.f_out(self.conv4(x))
        return x
    
class BatchNormConvBlock(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.Conv1d(ch,12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,24,3,padding=1)
        self.bn = nn.LazyBatchNorm1d()
        self.conv3 = nn.Conv1d(24,24,3,padding=1)
        self.bn2 = nn.LazyBatchNorm1d()
        self.conv4 = nn.Conv1d(24,ch*2,3,padding=1)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.bn(x)
        x = self.f_act(self.conv3(x))
        x = self.bn2(x)
        x = self.f_out(self.conv4(x))
        return x

class SingleBatchNormFCCBlock(torch.nn.Module):
    def __init__(self, dim, f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()
    
        self.conv1 = nn.LazyConv1d(12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,12,3,padding=1)
        self.conv3 = nn.Conv1d(12,12,3,padding=1)
        self.bn = nn.LazyBatchNorm1d()
        self.fc1 = nn.LazyLinear(2*dim[0]*dim[1])
        self.fc2 = nn.Linear(2*dim[0]*dim[1], dim[0]*dim[1])
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    
    def forward(self,x):
        bs,d0,d1 = x.shape
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.conv3(x)
        x = x.flatten(start_dim=1)
        x = self.f_act(self.bn(x))
        x = self.f_act(self.fc1(x))
        x = self.f_out(self.fc2(x))
        x = x.reshape(bs,d0*2,d1)
        return x

class FullBatchNormFCCBlock(torch.nn.Module):
    def __init__(self, dim, f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()
    
        self.conv1 = nn.LazyConv1d(12,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(12,12,3,padding=1)
        self.conv3 = nn.Conv1d(12,12,3,padding=1)
        self.bn = nn.LazyBatchNorm1d()
        self.fc1 = nn.LazyLinear(2*dim[0]*dim[1])
        self.bn1 = nn.LazyBatchNorm1d()
        self.fc2 = nn.Linear(2*dim[0]*dim[1], dim[0]*dim[1])
        self.bn2 = nn.LazyBatchNorm1d()
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    
    def forward(self,x):
        bs,d0,d1 = x.shape
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.conv3(x)
        x = x.flatten(start_dim=1)
        x = self.f_act(self.bn(x))
        x = self.f_act(self.bn1(self.fc1(x)))
        x = self.f_out(self.bn2(self.fc2(x)))
        x = x.reshape(bs,d0*2,d1)
        return x

class WideConv(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.LazyConv1d(256,3,padding=1)
        self.conv2 = nn.Conv1d(256,256,3,padding=1)
        self.conv3 = nn.Conv1d(256,ch*2,3,padding=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_out(self.conv3(x))
        return x
    
   
class WideBatchNormConv(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()

        self.conv1 = nn.Conv1d(ch,256,3,padding=1)
        self.conv2 = nn.Conv1d(256,256,3,padding=1)
        self.bn = nn.LazyBatchNorm1d()
        self.conv3 = nn.Conv1d(256,ch*2,3,padding=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.bn(self.conv2(x)))
        x = self.f_out(self.conv3(x))
        return x

#### CONDITIONED

class FCCCond(torch.nn.Module):
    def __init__(self, dim, f_act=nn.ReLU, f_out=nn.Tanh, pooling=False):
        super().__init__()
        self.pool = nn.MaxPool1d(2)
        self.conv1 = nn.LazyConv1d(32,3,padding=1) # size preserving 1D conv
        self.conv2 = nn.Conv1d(32,128,3,padding=1)
        self.conv3 = nn.Conv1d(128,128,3,padding=1)
        self.fc1 = nn.LazyLinear(2*dim[0]*dim[1])
        self.fc2 = nn.Linear(2*dim[0]*dim[1], dim[0]*dim[1])
        self.pool2 = nn.AvgPool1d(2) if pooling else None
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    
    def forward(self,x, context=None):
        bs,d0,d1 = x.shape
        if context is not None:
            if context.shape[2] == x.shape[2]:
                x = torch.cat((x , context), dim=1)
            elif context.shape[2] == 2*x.shape[2]:
                x = torch.cat((x , self.pool(context)), dim=1)
            else:
                raise ValueError
        
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_act(self.conv3(x))
        if(self.pool2 is not None):
            x = self.pool2(x)
        x = x.flatten(start_dim=1)
        x = self.f_act(self.fc1(x))
        x = self.f_out(self.fc2(x))
        x = x.reshape(bs,d0*2,d1)
        return x

class WideConvCond(torch.nn.Module):
    def __init__(self,ch,f_act=nn.ReLU, f_out=nn.Tanh):
        super().__init__()
        self.pool = nn.MaxPool1d(2)
        self.conv1 = nn.LazyConv1d(256,3,padding=1)
        self.conv2 = nn.Conv1d(256,256,3,padding=1)
        self.conv3 = nn.Conv1d(256,ch*2,3,padding=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)
        self.f_act = f_act()
        self.f_out = f_out()
    def forward(self,x,context=None):
        if context is not None:
            if context.shape[2] == x.shape[2]:
                x = torch.cat((x , context), dim=1)
            elif context.shape[2] == 2*x.shape[2]:
                x = torch.cat((x , self.pool(context)), dim=1)
            else:
                raise ValueError
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_out(self.conv3(x))
        return x

class Split(nf.flows.Split):
    def __init__(self,mode='channel'):
        super().__init__(mode)
    def forward(self, z, context=None):
        return super().forward(z)
    def inverse(self,z,context =None):
        return super().inverse(z)
    
class Merge(Split):
    def __init__(self, mode="channel"):
        super().__init__(mode)

    def forward(self, z, context=None):
        return super().inverse(z)

    def inverse(self, z, context=None):
        return super().forward(z)
    
class ActNorm(nf.flows.ActNorm):
    def __init__(self, dim):
        super().__init__(dim)
    def forward(self, z, context=None):
        return super().forward(z)
    def inverse(self, z, context=None):
        return super().inverse(z)

class ConditionalAffineCouplingBlock(nf.flows.Flow):
    """
    Affine Coupling layer including split and merge operation
    """

    def __init__(self, param_map, scale=True, scale_map="exp", split_mode="channel"):
        """Constructor

        Args:
          param_map: Maps features to shift and scale parameter (if applicable)
          scale: Flag whether scale shall be applied
          scale_map: Map to be applied to the scale parameter, can be 'exp' as in RealNVP or 'sigmoid' as in Glow
          split_mode: Splitting mode, for possible values see Split class
        """
        super().__init__()
        self.flows = nn.ModuleList([])
        # Split layer
        self.flows += [Split(split_mode)]
        # Affine coupling layer
        self.flows += [ConditionalAffineCoupling(param_map, scale, scale_map)]
        # Merge layer
        self.flows += [Merge(split_mode)]

    def forward(self, z, context=None):
        log_det_tot = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
        for flow in self.flows:
            z, log_det = flow(z,context=context)
            log_det_tot += log_det
        return z, log_det_tot

    def inverse(self, z, context=None):
        log_det_tot = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
        for i in range(len(self.flows) - 1, -1, -1):
            z, log_det = self.flows[i].inverse(z,context)
            log_det_tot += log_det
        return z, log_det_tot

class ConditionalAffineCoupling(nf.flows.Flow):
    """
    Affine Coupling layer as introduced conditioned
    """

    def __init__(self, param_map, scale=True, scale_map="exp"):
        """Constructor

        Args:
          param_map: Maps features to shift and scale parameter (if applicable)
          scale: Flag whether scale shall be applied
          scale_map: Map to be applied to the scale parameter, can be 'exp' as in RealNVP or 'sigmoid' as in Glow, 'sigmoid_inv' uses multiplicative sigmoid scale when sampling from the model
        """
        super().__init__()
        self.add_module("param_map", param_map)
        self.scale = scale
        self.scale_map = scale_map

    def forward(self, z, context=None):
        """
        z is a list of z1 and z2; ```z = [z1, z2]```
        z1 is left constant and affine map is applied to z2 with parameters depending
        on z1

        Args:
          z
          context
        """
        z1, z2 = z
        param = self.param_map(z1,context)

        if self.scale:
            shift = param[:, 0::2, ...]
            scale_ = param[:, 1::2, ...]
            if self.scale_map == "exp":
                z2 = z2 * torch.exp(scale_) + shift
                log_det = torch.sum(scale_, dim=list(range(1, shift.dim())))
            elif self.scale_map == "sigmoid":
                scale = torch.sigmoid(scale_ + 2)
                z2 = z2 / scale + shift
                log_det = -torch.sum(torch.log(scale), dim=list(range(1, shift.dim())))
            elif self.scale_map == "sigmoid_inv":
                scale = torch.sigmoid(scale_ + 2)
                z2 = z2 * scale + shift
                log_det = torch.sum(torch.log(scale), dim=list(range(1, shift.dim())))
            else:
                raise NotImplementedError("This scale map is not implemented.")
        else:
            z2 = z2 + param
            log_det = nf.flow.zero_log_det_like_z(z2)
        return [z1, z2], log_det

    def inverse(self, z,context=None):
        z1, z2 = z
        param = self.param_map(z1, context)

        if self.scale:
            shift = param[:, 0::2, ...]
            scale_ = param[:, 1::2, ...]
            if self.scale_map == "exp":
                z2 = (z2 - shift) * torch.exp(-scale_)
                log_det = -torch.sum(scale_, dim=list(range(1, shift.dim())))
            elif self.scale_map == "sigmoid":
                scale = torch.sigmoid(scale_ + 2)
                z2 = (z2 - shift) * scale
                log_det = torch.sum(torch.log(scale), dim=list(range(1, shift.dim())))
            elif self.scale_map == "sigmoid_inv":
                scale = torch.sigmoid(scale_ + 2)
                z2 = (z2 - shift) / scale
                log_det = -torch.sum(torch.log(scale), dim=list(range(1, shift.dim())))
            else:
                raise NotImplementedError("This scale map is not implemented.")
        else:
            z2 = z2 - param
            log_det = nf.flow.zero_log_det_like_z(z2)
        return [z1, z2], log_det