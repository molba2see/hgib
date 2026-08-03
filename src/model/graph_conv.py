import torch
from torch import Tensor


def _scatter_sum(values: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Sum ``values`` into rows selected by ``index`` using only PyTorch."""
    result = values.new_zeros((dim_size,) + values.shape[1:])
    result.index_add_(0, index, values)
    return result


def _scatter_softmax(values: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Softmax over groups identified by ``index`` (equivalent to PyG scatter)."""
    values = values.reshape(-1)
    group_max = values.new_full((dim_size,), -torch.inf)
    group_max.scatter_reduce_(0, index, values, reduce="amax", include_self=True)

    exponent = torch.exp(values - group_max[index])
    group_sum = _scatter_sum(exponent, index, dim_size)
    return (exponent / group_sum[index].clamp_min(torch.finfo(values.dtype).tiny)).unsqueeze(-1)


class GraphConvLayer(torch.nn.Module):
    """Lightweight graph convolution with GCN or target-guided normalization.

    This is the small subset of ``torch_geometric.nn.MessagePassing`` that the
    project uses, implemented with native PyTorch indexed operations.
    """

    def __init__(self, in_channels, out_channels, norm_type):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm_type = norm_type

    def gcn_norm(self, edge_index, num_nodes, weight=None):
        edge_weight = (
            torch.ones(edge_index.size(1), device=edge_index.device, dtype=torch.float32)
            if weight is None else weight
        )
        row, col = edge_index[0], edge_index[1]
        degree = _scatter_sum(edge_weight, col, num_nodes)
        degree_inv_sqrt = degree.pow(-0.5)
        degree_inv_sqrt.masked_fill_(torch.isinf(degree_inv_sqrt), 0)
        return edge_index, degree_inv_sqrt[row] * edge_weight * degree_inv_sqrt[col]

    def tda_norm(self, edge_index, x, target_emb, num_nodes, weight=None):
        key, query = edge_index[0], edge_index[1]
        attention_score = (target_emb[key] * x[query]).sum(dim=-1, keepdim=True)
        edge_weight = _scatter_softmax(attention_score, key, num_nodes)
        return edge_index, edge_weight

    def forward(self, x, edge_index, target_emb=None, weight=None):
        num_nodes = x.size(0)
        if self.norm_type == 'tda':
            edge_index, edge_weight = self.tda_norm(
                edge_index, x, target_emb, num_nodes, weight=weight
            )
        elif self.norm_type == 'gcn':
            edge_index, edge_weight = self.gcn_norm(edge_index, num_nodes, weight=weight)
        else:
            raise ValueError('Invalid normalization type')

        row, col = edge_index[0], edge_index[1]
        messages = edge_weight.reshape(-1, 1).to(x.dtype) * x[row]
        return _scatter_sum(messages, col, num_nodes)
