"""Read causally sliced SITE51 data for the shared RCA and What-if encoder."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

import site51_ems_features as ems

CLASSES = ('normal', 'link_down', 'link_flap', 'link_packet_corruption', 'cpu_overload')
ACTIONS = ('restore_link', 'wait_stable_up', 'clear_corruption', 'reduce_cpu_work')
SPLITS = ('train', 'validation', 'test')
HISTORY = 15
HORIZONS = (30, 60)
SUMMARIES = (1, 5, 15)
GROUPS = ('edge', 'node', 'cpu', 'flow', 'flow_cohort')
FEATURE_MODES = ('full', 'no_port_state', 'common_kpi', 'selected_kpi', 'ems_archive', 'raw_kpi')
SELECTED_SUMMARIES = ('edge_summary', 'node_cpu_summary', 'adjacent_edge_summary')
PORT_STATES = {'sender_admin_up', 'sender_oper_up', 'receiver_admin_up', 'receiver_oper_up'}
OPER_STATES = {'sender_oper_up', 'receiver_oper_up'}
COMMON_FEATURES = {
    'edge': {'sender_tx_bps', 'receiver_rx_bps', 'sender_tx_pps', 'receiver_rx_pps',
             'sender_tx_errors_per_second', 'receiver_rx_errors_per_second',
             'sender_tx_dropped_per_second', 'receiver_rx_dropped_per_second'},
    'cpu': {'utilization_pct_of_quota'},
}
EDGE_DERIVED = (
    ('directional_aggregate_packet_rate_imbalance', 1),
    ('tx_bps_change_1s', 2), ('rx_bps_change_1s', 2),
    ('tx_bps_recent_3s_vs_previous_5s', 8), ('rx_bps_recent_3s_vs_previous_5s', 8),
)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Moments:
    def __init__(self, width):
        self.count = np.zeros(width, dtype=np.int64)
        self.total = np.zeros(width)
        self.squares = np.zeros(width)

    def add(self, values):
        values = values.reshape(-1, len(self.count))
        clean = np.where(np.isfinite(values), values, 0).astype(np.float64)
        self.count += np.isfinite(values).sum(0)
        self.total += clean.sum(0)
        self.squares += np.square(clean).sum(0)

    def parameters(self):
        count = np.maximum(self.count, 1)
        mean = self.total / count
        scale = np.sqrt(np.maximum(self.squares / count - mean**2, 0))
        scale[scale < 1e-6] = 1
        return mean.astype(np.float32), scale.astype(np.float32)


def transform(values, parameters):
    mean, scale = parameters
    valid = np.isfinite(values)
    standardized = np.where(valid, (values - mean) / scale, 0)
    return np.concatenate((standardized.clip(-12, 12), valid), axis=-1)


def means(values):
    count = np.isfinite(values).sum(0)
    result = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(np.nansum(values, axis=0), count, out=result, where=count > 0)
    return result


def summaries(values, stats):
    return np.concatenate([transform(means(values[-span:]), stats) for span in SUMMARIES], axis=-1)


def derive_edge(values, columns):
    """Use observed port rates, with no flow traces or fault-specific masks."""
    tx, rx, tx_pps, rx_pps = np.moveaxis(values[..., columns], -1, 0)
    packets = (tx_pps - rx_pps) / (tx_pps + rx_pps + 1)
    levels = np.stack((tx, rx), axis=-1)
    steps = np.full_like(levels, np.nan)
    before, after = levels[:-1], levels[1:]
    steps[1:] = (after - before) / (after + before + 8192)
    recent_change = np.full_like(levels, np.nan)
    if len(values) >= 8:
        windows = np.lib.stride_tricks.sliding_window_view(levels, 8, axis=0)
        older = means(np.moveaxis(windows[..., :5], -1, 0))
        recent = means(np.moveaxis(windows[..., 5:], -1, 0))
        enough = (np.isfinite(windows[..., :5]).sum(-1) >= 3) & (np.isfinite(windows[..., 5:]).sum(-1) >= 2)
        recent_change[7:] = np.where(enough, (recent - older) / (recent + older + 8192), np.nan)
    return np.concatenate((values, packets[..., None], steps, recent_change), axis=-1)


class SiteData:
    def __init__(self, root, feature_mode='full', observed_root=None, *, exclude_packet_corruption=False,
                 omit_port_state=False, history=HISTORY):
        if feature_mode not in FEATURE_MODES:
            raise ValueError(f'Unknown feature mode {feature_mode}')
        if omit_port_state and feature_mode != 'raw_kpi':
            raise ValueError('The port-state switch applies to raw_kpi observations')
        if history < 1 or (history != HISTORY and feature_mode != 'raw_kpi'):
            raise ValueError('A positive custom history is supported for raw_kpi observations')
        self.history = history
        self.feature_mode = feature_mode
        self.derive_traffic = feature_mode == 'common_kpi'
        self.ems_archive = feature_mode == 'ems_archive'
        self.raw_observations = feature_mode == 'raw_kpi'
        self.common_observations = feature_mode in ('common_kpi', 'selected_kpi', 'ems_archive', 'raw_kpi')
        self.observed_root = Path(observed_root).resolve() if observed_root is not None else None
        self.aux_stats = {}
        self.aux_window = None
        self.root = Path(root)
        self.summary = read(self.root / 'summary.json')
        self.rca = rows(self.root / 'rca.jsonl')
        self.whatif = rows(self.root / 'whatif.jsonl')
        if (len(self.rca), len(self.whatif)) != (self.summary['rca_rows'], self.summary['whatif_rows']):
            raise ValueError('Dataset manifest row counts do not match')
        self.classes = CLASSES
        self.actions = ACTIONS
        if exclude_packet_corruption:
            self.classes = tuple(name for name in CLASSES if name != 'link_packet_corruption')
            self.actions = tuple(name for name in ACTIONS if name != 'clear_corruption')
            self.rca = [row for row in self.rca if not row['case_id'].startswith('link_packet_corruption-')]
            self.whatif = [row for row in self.whatif if not row['case_id'].startswith('link_packet_corruption-')]
        if self.ems_archive:
            self.rca = [row for row in self.rca if row['frame_slice'][1] in ems.RCA_CUTOFFS]
        paths, use = {}, {}
        split_by_seed = {}
        for row in self.rca + self.whatif:
            name = row['inputs']
            split = row['split']
            seed = row['case_id'].split('-')[1]
            if split not in SPLITS or split_by_seed.setdefault(seed, split) != split:
                raise ValueError('Invalid split or background overlap')
            paths.setdefault(name, split)
            if paths[name] != split:
                raise ValueError('The same input trajectory appeared in multiple splits')
            end = row['frame_slice'][1]
            if end - row['frame_slice'][0] < self.history:
                raise ValueError('Observation window is shorter than the selected model history')
            use[name] = max(use.get(name, 0), end)
        self.names = tuple(paths)
        self.ids = {key: i for i, key in enumerate(self.names)}
        self.counts = {split: dict(backgrounds=sum(s == split for s in split_by_seed.values()),
                                  rca=sum(row['split'] == split for row in self.rca),
                                  whatif=sum(row['split'] == split for row in self.whatif)) for split in SPLITS}
        ref = self.root / self.names[0]
        self.index = read(ref.parent / 'index.json')
        with np.load(ref) as source:
            self.edges = source['edge_index']
            self.edge_to_link = source['edge_to_link_index']
            self.node_static = source['node_static_features'].astype(np.float32)
            self.edge_static = source['edge_static_features'].astype(np.float32)
        self.nodes = len(self.node_static)
        self.routers = np.flatnonzero(self.node_static[:, 0] == 1)
        degree = Counter()
        self.slots = []
        for node in self.edges[0]:
            self.slots.append(degree[node])
            degree[node] += 1
        self.max_ports = max(degree.values())
        self.link_endpoints = np.stack([self.edges[:, np.flatnonzero(self.edge_to_link == link)[0]]
                                       for link in range(len(self.index['link_ids']))], axis=1)
        self.link_is_isp = np.array([self.edge_static[np.flatnonzero(self.edge_to_link == i)[0], 0] > 0
                                     for i in range(self.link_endpoints.shape[1])])
        self.adjacency = np.zeros((self.nodes, self.nodes), dtype=np.float32)
        self.adjacency[tuple(self.edges)] = 1
        self.distances = np.where(self.adjacency, 1.0, np.inf).astype(np.float32)
        np.fill_diagonal(self.distances, 0)
        for k in range(self.nodes):
            self.distances = np.minimum(self.distances, self.distances[:, k:k+1] + self.distances[k:k+1])
        if not np.isfinite(self.distances).all():
            raise ValueError('Disconnected telemetry graph')
        raw_defs = self.index['feature_definitions']
        self.input_columns = {}
        for key in ('edge', 'node', 'cpu', 'flow', 'probe'):
            names = [name for name, _ in raw_defs[key]]
            if self.common_observations:
                allowed = COMMON_FEATURES.get(key, set())
                if self.raw_observations and not omit_port_state and key == 'edge':
                    allowed = allowed | OPER_STATES
                names = [name for name in names if name in allowed]
            elif feature_mode == 'no_port_state' and key == 'edge':
                names = [name for name in names if name not in PORT_STATES]
            if names:
                raw_names = [name for name, _ in raw_defs[key]]
                self.input_columns[key] = [raw_names.index(name) for name in names]
        self.input_defs = {key: [raw_defs[key][i] for i in ix] for key, ix in self.input_columns.items()}
        if self.derive_traffic:
            needed = ('sender_tx_bps', 'receiver_rx_bps', 'sender_tx_pps', 'receiver_rx_pps')
            self.derived_columns = [[name for name, _ in self.input_defs['edge']].index(k) for k in needed]
            self.input_defs['edge'].extend((name, 'fraction') for name, _ in EDGE_DERIVED)
        self.groups = tuple(COMMON_FEATURES) if self.common_observations else GROUPS
        self.target_columns = {
            key: [i for i, (name, _) in enumerate(raw_defs[key])
                  if name in COMMON_FEATURES[key]] if self.common_observations else
            [i for i, (name, _) in enumerate(raw_defs[key]) if (key, name) != ('flow', 'offered_bps')]
            for key in self.groups
        }
        self.target_defs = {key: [raw_defs[key][i] for i in ix] for key, ix in self.target_columns.items()}
        if self.ems_archive:
            self.oper_column = [name for name, _ in raw_defs['edge']].index('sender_oper_up')
            self.ems_summary_defs = {'edge': self.input_defs['edge'] + ems.EVENT_DEFS, 'cpu': self.input_defs['cpu']}
            self.input_defs = {'edge': ems.EVENT_DEFS}
            self.ems_query_ends = defaultdict(set)
            for row in self.rca + self.whatif:
                end = row['frame_slice'][1]
                if end < ems.KPI_SECONDS:
                    raise ValueError('EMS inputs require a full minute before each query')
                self.ems_query_ends[row['inputs']].add(end)
        self.observed = None
        if feature_mode == 'selected_kpi':
            if self.observed_root is None:
                raise ValueError('Selected KPI inputs require the extracted feature directory')
            self.observed = read(self.observed_root / 'manifest.json')
            if (self.observed['source_plan_hash'] != self.summary['plan_hash']
                    or set(self.observed['trajectories']) != set(self.names)
                    or self.observed['definitions']['edge_raw'] != self.input_defs['edge']
                    or self.observed['definitions']['node_cpu_raw'] != self.input_defs['cpu']):
                raise ValueError('Extracted features do not match the SITE51 dataset')
        self.input_stats = self._input_parameters(paths, use)
        self.window, self.wi, self.target_stats = self._load_features(use)
        self.rca_parts = {s: self._rca_part(s) for s in SPLITS}
        self.whatif_parts = {s: self._whatif_part(s) for s in SPLITS}

    def _input_parameters(self, paths, use):
        moments = {key: Moments(len(defs)) for key, defs in self.input_defs.items()}
        aux_moments = {k: Moments(len(self.observed['definitions'][k])) for k in SELECTED_SUMMARIES} if self.observed else {}
        if self.ems_archive:
            aux_moments = {key: Moments(len(defs)) for key, defs in self.ems_summary_defs.items()}
        for name, split in paths.items():
            if split == 'train':
                if self.observed:
                    features, summary = self._observations(name, use[name])
                    for key, values in summary.items():
                        aux_moments[key].add(values)
                else:
                    with np.load(self.root / name) as source:
                        if self.ems_archive:
                            features, summary = self._ems_observations(source, use[name])
                        else:
                            features = self._features(source, use[name])
                if self.ems_archive:
                    ends = np.array(sorted(self.ems_query_ends[name])) - 1
                    event_frames = np.unique(ends[:, None] - np.arange(HISTORY) * ems.EVENT_STEP_SECONDS)
                    features = {key: values[event_frames] for key, values in features.items()}
                    for key, values in summary.items():
                        aux_moments[key].add(values[ends])
                for key, values in features.items():
                    moments[key].add(values)
        self.aux_stats = {key: value.parameters() for key, value in aux_moments.items()}
        return {key: item.parameters() for key, item in moments.items()}

    def _observations(self, name, frames):
        entry = self.observed['trajectories'][name]
        if entry['frames'] < frames:
            raise ValueError(f'Incomplete extracted feature sequence for {name}')
        with np.load(self.observed_root / entry['file']) as archive:
            if (not np.array_equal(archive['edge_index'], self.edges)
                    or not np.array_equal(archive['edge_to_link_index'], self.edge_to_link)
                    or not np.array_equal(archive['frame_number'][:frames], np.arange(1, frames + 1))):
                raise ValueError(f'Extracted feature order differs for {name}')
            raw = {'edge': archive['edge_raw'][:frames], 'cpu': archive['node_cpu_raw'][:frames]}
            return raw, {key: archive[key][:frames] for key in SELECTED_SUMMARIES}

    def _pack_aux(self, summary):
        normalized = {key: transform(value, self.aux_stats[key]) for key, value in summary.items()}
        edge = np.concatenate((normalized['edge_summary'], normalized['adjacent_edge_summary']), axis=-1)
        frames, _, width = edge.shape
        per_port = np.zeros((frames, self.nodes, self.max_ports, width), dtype=np.float32)
        per_port[:, self.edges[0], self.slots] = edge
        return np.concatenate((per_port.reshape(frames, self.nodes, -1), normalized['node_cpu_summary']), axis=-1)

    def _ems_observations(self, source, frames):
        return ems.observations(source, frames, self.oper_column, self.input_columns['edge'],
                                self.input_columns['cpu'])

    def _pack_ems_aux(self, normalized):
        edge = normalized['edge']
        frames, _, width = edge.shape
        ports = np.zeros((frames, self.nodes, self.max_ports, width), dtype=np.float32)
        ports[:, self.edges[0], self.slots] = edge
        return np.concatenate((ports.reshape(frames, self.nodes, -1), normalized['cpu']), axis=-1)

    def _features(self, source, frames):
        feature = {key: source[key + '_features'][:frames, :, indices] for key, indices in self.input_columns.items()}
        if self.derive_traffic:
            feature['edge'] = derive_edge(feature['edge'], self.derived_columns)
        return feature

    def _load_features(self, use):
        queries = defaultdict(list)
        for row in self.whatif:
            queries[row['inputs']].append(row)
        data, auxiliary, active = None, None, {}
        target_moments = {key: Moments(len(self.target_defs[key])) for key in self.groups}
        self.offset = np.cumsum([0] + [use[name] for name in self.names], dtype=np.int64)[:-1]
        for i, name in enumerate(self.names):
            with np.load(self.root / name) as source:
                if not (np.array_equal(source['edge_index'], self.edges)
                        and np.array_equal(source['edge_to_link_index'], self.edge_to_link)):
                    raise ValueError(f'Graph ordering changed for {name}')
                frames = use[name]
                if self.ems_archive:
                    feature, summary = self._ems_observations(source, frames)
                    ems_context = {key: transform(values, self.aux_stats[key]) for key, values in summary.items()}
                    aux = self._pack_ems_aux(ems_context)
                elif self.observed:
                    feature, summary = self._observations(name, frames)
                    aux = self._pack_aux(summary)
                else:
                    feature = self._features(source, frames)
                if self.ems_archive or self.observed:
                    if auxiliary is None:
                        auxiliary = np.empty((sum(use.values()), *aux.shape[1:]), dtype=np.float32)
                    auxiliary[self.offset[i]:self.offset[i] + frames] = aux
                pairs = source['site51_flow_pair_index'] if 'flow' in self.input_defs else None
                probe_pairs = source['probe_pair_index'] if 'probe' in self.input_defs else None
                x = self._pack(feature, pairs, probe_pairs)
                if data is None:
                    data = np.empty((sum(use.values()), *x.shape[1:]), dtype=np.float32)
                data[self.offset[i]:self.offset[i] + frames] = x
                for row in queries[name]:
                    end = row['frame_slice'][1]
                    if self.ems_archive:
                        context = {key: values[end - 1] for key, values in ems_context.items()}
                    else:
                        recent = {k: v[end-self.history:end].copy() for k, v in feature.items()}
                        if self.derive_traffic:
                            edge = recent['edge']
                            for offset, (_, span) in enumerate(EDGE_DERIVED, start=len(self.input_columns['edge'])):
                                edge[:span-1, :, offset] = np.nan
                        if self.raw_observations:
                            # Keep every frame in chronological order for each port or device.
                            context = {k: transform(v, self.input_stats[k]).transpose(1, 0, 2).reshape(v.shape[1], -1)
                                       for k, v in recent.items()}
                        else:
                            context = {k: summaries(v, self.input_stats[k]) for k, v in recent.items()}
                    with np.load(self.root / row['label_file']) as target:
                        if tuple(row['forecast_seconds']) != HORIZONS:
                            raise ValueError('Forecast horizons differ within the dataset')
                        y = {key: target['treated_' + key][..., ix] for key, ix in self.target_columns.items()}
                    if row['split'] == 'train':
                        for key, v in y.items():
                            target_moments[key].add(v)
                    active[row['run_id']] = (context, pairs, y)
        if auxiliary is not None:
            self.aux_window = torch.from_numpy(auxiliary)
        return (torch.from_numpy(data), active,
                {key: value.parameters() for key, value in target_moments.items()})

    def _pack(self, feature, pairs, probe_pairs):
        normalized = {key: transform(value, self.input_stats[key]) for key, value in feature.items()}
        frames = feature['edge'].shape[0]
        port_width = normalized['edge'].shape[-1] + self.edge_static.shape[-1]
        ports = np.zeros((frames, self.nodes, self.max_ports, port_width), dtype=np.float32)
        ports[:, self.edges[0], self.slots] = np.concatenate((normalized['edge'], np.broadcast_to(
            self.edge_static, (frames, *self.edge_static.shape))), axis=-1)
        if self.common_observations:
            if self.derive_traffic:
                width = len(self.input_defs['edge'])
                base = len(self.input_columns['edge'])
                self.history_columns = [
                    (span, [slot * port_width + pos + mask * width for slot in range(self.max_ports)
                            for mask in (0, 1)]) for pos, (_, span) in enumerate(EDGE_DERIVED, start=base) if span > 1
                ]
            cpu = [normalized['cpu']] if 'cpu' in normalized else []
            return np.concatenate((ports.reshape(frames, self.nodes, -1), *cpu,
                                   np.broadcast_to(self.node_static, (frames, *self.node_static.shape))), axis=-1)
        flow = normalized['flow']
        flow_on_nodes = np.zeros((frames, self.nodes, flow.shape[-1] * 2 + 2), dtype=np.float32)
        d = flow.shape[-1]
        for i, (source, destination) in enumerate(pairs):
            flow_on_nodes[:, source, :d] = flow[:, i]
            flow_on_nodes[:, destination, d:2*d] = flow[:, i]
        flow_on_nodes[:, pairs[0, 0], -2] = 1
        flow_on_nodes[:, pairs[0, 1], -1] = 1
        probe = normalized['probe']
        probe_on_nodes = np.zeros((frames, self.nodes, probe.shape[-1] + 2), dtype=np.float32)
        for i, (source, destination) in enumerate(probe_pairs.T):
            probe_on_nodes[:, [source, destination], :-2] = probe[:, i:i+1]
            probe_on_nodes[:, source, -2] = 1
            probe_on_nodes[:, destination, -1] = 1
        return np.concatenate((normalized['node'], normalized['cpu'], ports.reshape(frames, self.nodes, -1),
                               flow_on_nodes, probe_on_nodes,
                               np.broadcast_to(self.node_static, (frames, *self.node_static.shape))), axis=-1)

    def _rca_part(self, split):
        selected = [row for row in self.rca if row['split'] == split]
        def location(row):
            if row['fault_type'] == 'normal':
                return -1
            if row['target']['kind'] == 'node':
                return int(np.flatnonzero(self.routers == row['target_index']).item())
            return row['target_index']
        return dict(ends=torch.tensor([self.offset[self.ids[r['inputs']]] + r['frame_slice'][1] for r in selected]),
                    frame_ends=torch.tensor([r['frame_slice'][1] for r in selected]),
                    y=torch.tensor([self.classes.index(r['fault_type']) for r in selected]),
                    location=torch.tensor([location(r) for r in selected]),
                    case_ids=[r['case_id'] for r in selected])

    def _whatif_part(self, split):
        selected = [row for row in self.whatif if row['split'] == split]
        cases = list(dict.fromkeys(row['inputs'] for row in selected))
        by_name = {row['inputs']: row for row in selected}
        context, pairs, targets = [], [], []
        ends, conditions, candidates, action_distances, exact_edges = [], [], [], [], []
        for name in cases:
            ends.append(self.offset[self.ids[name]] + by_name[name]['frame_slice'][1])
        for row in selected:
            summary, pair, y = self.wi[row['run_id']]
            context.append(summary)
            if pair is not None:
                pairs.append(pair)
            targets.append(y)
            action, target = row['action'], row['action_target']
            code = np.zeros(len(self.actions) + 2, dtype=np.float32)
            code[self.actions.index(action['id'])] = 1
            code[-2] = action['parameters'].get('hold_s', 0) / 15
            code[-1] = action['parameters'].get('remaining_fraction', 0)
            conditions.append(code)
            if target['kind'] == 'link':
                link = self.index['link_ids'].index(target['link_id'])
                selected_nodes = self.link_endpoints[:, link]
                exact_edges.append(self.edge_to_link == link)
            else:
                node = self.index['node_ids'].index(target['node_id'])
                selected_nodes = [node, node]
                exact_edges.append(np.zeros(len(self.edge_to_link), dtype=bool))
            candidates.append(selected_nodes)
            action_distances.append(self.distances[:, selected_nodes].min(axis=1))
        return dict(ends=torch.tensor(ends), case_index=torch.tensor([cases.index(r['inputs']) for r in selected]),
                    context={k: torch.from_numpy(np.stack([o[k] for o in context])) for k in context[0]},
                    **({'pairs': torch.from_numpy(np.stack(pairs))} if pairs else {}),
                    condition=torch.from_numpy(np.stack(conditions)),
                    target_nodes=torch.from_numpy(np.stack(candidates)),
                    action_distances=torch.from_numpy(np.stack(action_distances)),
                    exact_edges=torch.from_numpy(np.stack(exact_edges)),
                    y={k: torch.from_numpy(np.stack([o[k] for o in targets])) for k in self.groups},
                    run_ids=[r['run_id'] for r in selected])

    def input(self, ends, history=None):
        history = self.history if history is None else history
        step = ems.EVENT_STEP_SECONDS if self.ems_archive else 1
        frames = ends[:, None] - 1 - torch.arange(history - 1, -1, -1) * step
        window = self.window[frames]
        if self.derive_traffic:
            for span, columns in self.history_columns:
                window[:, :span-1, :, columns] = 0
        x = window.permute(0, 3, 2, 1).contiguous()
        return (x, self.aux_window[ends - 1]) if self.aux_window is not None else x
