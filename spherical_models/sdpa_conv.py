import torch
import math
import torch_geometric

class SDPAConv (torch.nn.Module):
    r"""Class for implementing Sphere Directional and Position-Aware convolution
    """
    def __init__(self,  in_channels, out_channels, kernel_size, node_dim=0, bias=True):
        super(SDPAConv, self).__init__()

        assert node_dim >= 0
        self.node_dim = node_dim

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        self.weight = torch.nn.Parameter(torch.Tensor(kernel_size, in_channels, out_channels))

        if bias:
            self.bias = torch.nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()


    def reset_parameters(self):
        # Took it from torch.nn.Conv2d()
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # torch.nn.init.xavier_uniform_(self.weight, gain=2.)
        if self.bias is not None:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)
        # Took it from torch_geometric.nn.ChebConv
        # torch_geometric.nn.inits.glorot(self.weight)
        # torch_geometric.nn.inits.zeros(self.bias)


    def forward(self, x, neighbors_indices, neighbors_weights, valid_index=None):
        # in case of 1x1 convolution, the neighbors_indices and neighbors_weights are not needed
        assert (self.kernel_size-1)<=neighbors_weights.size(1) or self.kernel_size==1, "size does not match"
        if self.kernel_size > 1:
            neighbors_indices = neighbors_indices[:, :self.kernel_size-1]
            neighbors_weights = neighbors_weights[:, :self.kernel_size-1]
            if valid_index is not None: valid_index = valid_index[:, :self.kernel_size-1]
        
        out = torch.matmul(x, self.weight[0])

        # test_out = torch.zeros(x.size(), dtype=x.dtype)
        # for k in range(neighbors_weights.size(1)):
        #     test_out += torch.mul(neighbors_weights.narrow(dim=1, start=k, length=1), x.index_select(self.node_dim, neighbors_indices[:, k]))
        # print("test_out finished")

        for k in range(1, self.kernel_size):
            col = k-1
            if valid_index is None:
                s = torch.mul(neighbors_weights.narrow(dim=1, start=col, length=1), x.index_select(self.node_dim, neighbors_indices[:, col]))   # or I could use neighbors_weights[:,col].view(-1, 1)
                out += torch.matmul(s, self.weight[k])
            else:
                valid_rows = valid_index[:, col]
                s = torch.mul(neighbors_weights[valid_rows, col].view(-1, 1), x.index_select(self.node_dim, neighbors_indices[valid_rows, col]))
                out[:, valid_rows, :] += torch.matmul(s, self.weight[k])

        if self.bias is not None:
            out += self.bias

        return out


class SDPAConvTranspose (SDPAConv):
    r"""Class for implementing Sphere Directional and Position-Aware transposed convolution
    """
    def __init__(self,  in_channels, out_channels, kernel_size, upscale_factor, node_dim=0, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, node_dim, bias)
        self.upscale_factor = upscale_factor
        self.weight = torch.nn.Parameter(torch.Tensor(kernel_size, in_channels, out_channels))
        self.reset_parameters()

    def forward(self, x, neighbors_indices, neighbors_weights, valid_index=None):
        # in case of 1x1 convolution, the neighbors_indices and neighbors_weights are not needed
        assert (self.kernel_size-1)<=neighbors_weights.size(1) or self.kernel_size==1, "size does not match"
        assert x.size(self.node_dim)*self.upscale_factor==neighbors_weights.size(0), "neighbor structure should match output resolution"
        if self.kernel_size > 1:
            neighbors_indices = neighbors_indices[:, :self.kernel_size-1]
            neighbors_weights = neighbors_weights[:, :self.kernel_size-1]
            if valid_index is not None: valid_index = valid_index[:, :self.kernel_size-1]
        
        out = torch.zeros(x.size(0), x.size(self.node_dim)*self.upscale_factor, self.out_channels, dtype=x.dtype, device=x.device)
        out[:,::self.upscale_factor,:] += torch.matmul(x, self.weight[0])
        
        for k in range(1, self.kernel_size):
            col = k-1
            # neighbor structure corresponding to input resolution
            nb_indices_in = neighbors_indices[::self.upscale_factor,col] # output indices at input resolution pixels
            nb_weights_in = neighbors_weights[::self.upscale_factor,col]
            if valid_index is None:
                s = torch.mul(nb_weights_in[:,None], x)
                # invalid neighbors will be multiplied by 0 and added to 0th pixel
                out.index_add_(1, nb_indices_in, torch.matmul(s, self.weight[k]))
            else:
                valid_rows = valid_index[::self.upscale_factor,col]
                s = torch.mul(nb_weights_in[valid_rows,None], x.index_select(self.node_dim, torch.arange(x.size(self.node_dim))[valid_rows]))
                out.index_add_(1, nb_indices_in[valid_rows], torch.matmul(s, self.weight[k]))
        if self.bias is not None:
            out += self.bias

        return out