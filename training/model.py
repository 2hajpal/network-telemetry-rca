import math
import torch
from torch import nn

MATCHED_VARIANTS = ('local_mlp', 'local_gnn', 'local_transformer', 'local_gnn_transformer')


class DeviceEncoder(nn.Module):
    """Apply the same device MLP, optionally followed by time and graph processing."""

    def __init__(self, channels, width, history, adjacency, spatial):
        super().__init__()
        self.history = history
        self.local = nn.Sequential(nn.Linear(channels, 32), nn.ReLU(), nn.Linear(32, width), nn.ReLU())
        self.temporal = None
        if history > 1:
            self.position = nn.Parameter(torch.empty(history, width))
            nn.init.normal_(self.position, std=.02)
            self.temporal = nn.TransformerEncoderLayer(width, nhead=3, dim_feedforward=2 * width,
                                                       dropout=0., batch_first=True)
        self.message = None
        if spatial:
            self.register_buffer('neighbors', adjacency / adjacency.sum(1, keepdim=True).clamp_min(1))
            self.message = nn.Linear(width, width, bias=False)

    def forward(self, x):
        if x.size(-1) != self.history:
            raise ValueError(f'Expected {self.history} observations per device')
        # Each sequence belongs to one device in one example.
        z = self.local(x.permute(0, 2, 3, 1))
        if self.temporal is None:
            z = z[:, :, 0]
        else:
            batch, devices, _, width = z.shape
            sequence = z.flatten(0, 1) + self.position
            z = self.temporal(sequence)[:, -1].reshape(batch, devices, width)
        if self.message is not None:
            z = z + self.message(self.neighbors @ z)
        return z


class CandidateLinkEncoder(nn.Module):
    """Read both directed observations of each physical link from the packed device ports."""

    def __init__(self, data, width, history):
        super().__init__()
        links = torch.as_tensor(data.edge_to_link).long()
        if not torch.all(links.bincount(minlength=len(data.link_is_isp)) == 2):
            raise ValueError('Each physical link must have two directed ports')
        pairs = links.argsort(stable=True).reshape(-1, 2)
        edge_index = torch.as_tensor(data.edges)
        nodes = edge_index[0, pairs]
        if not torch.equal(nodes.flip(1), edge_index[1, pairs]):
            raise ValueError('The two port records must have reversed endpoints')
        features = 2 * len(data.input_defs['edge'])  # standardized readings and validity masks
        port_width = features + data.edge_static.shape[-1]
        offsets = torch.as_tensor(data.slots)[pairs] * port_width
        self.register_buffer('port_nodes', nodes[..., None])
        self.register_buffer('port_columns', offsets[..., None] + torch.arange(features))
        self.port_projection = nn.Sequential(nn.Linear(features, width), nn.ReLU())
        self.encoder = DeviceEncoder(width, width, history, adjacency=None, spatial=False)

    def forward(self, x):
        ports = x[:, self.port_columns, self.port_nodes, :]  # batch, link, direction, channel, time
        # Use the same projection for each direction; reversing a physical link preserves its score.
        link = self.port_projection(ports.transpose(-1, -2)).mean(dim=2)
        return self.encoder(link.permute(0, 3, 1, 2))


class SiteRca(nn.Module):
    def __init__(self, data, variant, *, candidate_ports=False):
        super().__init__()
        self.variant = variant
        if variant not in MATCHED_VARIANTS:
            raise ValueError(variant)
        self.history = data.history if 'transformer' in variant else 1
        self.size = 30
        self.register_buffer('adjacency', torch.from_numpy(data.adjacency))
        self.register_buffer('ends', torch.from_numpy(data.link_endpoints))
        self.register_buffer('link_is_isp', torch.from_numpy(data.link_is_isp))
        self.isp_count = int(data.link_is_isp.sum())
        self.register_buffer('routers', torch.from_numpy(data.routers))
        channels = data.window.size(-1)
        link_classes = sum(name.startswith('link_') for name in data.classes)
        self.link_head = nn.Sequential(nn.Linear(self.size * 3, 64), nn.ReLU(), nn.Linear(64, link_classes))
        self.router_head = nn.Sequential(nn.Linear(self.size * 2, 48), nn.ReLU(), nn.Linear(48, 1))
        self.event_head = nn.Sequential(nn.Linear(self.size * 2, 64), nn.ReLU(), nn.Linear(64, len(data.classes)))
        self.device_encoder = DeviceEncoder(channels, self.size, self.history, self.adjacency,
                                                spatial='gnn' in variant)
        self.candidate_encoder = None
        if candidate_ports:
            if variant not in MATCHED_VARIANTS:
                raise ValueError('Candidate port inputs require a matched device encoder')
            self.candidate_encoder = CandidateLinkEncoder(data, self.size, self.history)
            original = self.link_head[0]
            expanded = nn.Linear(original.in_features + self.size, original.out_features)
            with torch.no_grad():
                expanded.weight[:, :original.in_features].copy_(original.weight)
                expanded.bias.copy_(original.bias)
            self.link_head[0] = expanded


    def embed(self, x):
        return self.device_encoder(x)

    def forward(self, x):
        z = self.embed(x)
        mean = z.mean(dim=1)
        source, destination = z[:, self.ends[0]], z[:, self.ends[1]]
        graph_state = mean[:, None, :]
        link_features = [source + destination, (source - destination).abs(), graph_state.expand_as(source)]
        if self.candidate_encoder is not None:
            link_features.append(self.candidate_encoder(x))
        link_logits = self.link_head(torch.cat(link_features, dim=-1))
        link_logits = link_logits.masked_fill(~self.link_is_isp[None, :, None], -torch.inf)
        routers = z[:, self.routers]
        cpu_logits = self.router_head(torch.cat((routers, graph_state.expand_as(routers)), dim=-1)).squeeze(-1)
        event = self.event_head(torch.cat((mean, z.amax(dim=1)), dim=-1))
        evidence = torch.cat((link_logits.logsumexp(dim=1) - math.log(self.isp_count),
                              cpu_logits.logsumexp(dim=1, keepdim=True) - math.log(len(self.routers))), dim=-1)
        return torch.cat((event[:, :1], event[:, 1:] + evidence), dim=-1), link_logits, cpu_logits
