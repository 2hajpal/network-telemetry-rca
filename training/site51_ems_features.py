"""Build EMS-style observations from archived SITE51 port and CPU samples."""

import numpy as np

KPI_SECONDS = 60
EVENT_STEP_SECONDS = 4
RCA_CUTOFFS = (60, 70, 80, 90)
EVENT_DEFS = [
    ('sender_oper_up', 'boolean'),
    ('observed_down_events', 'count'),
    ('observed_clear_events', 'count'),
    ('observed_open_down_elapsed', 's'),
    ('last_observed_closed_down_duration', 's'),
]


def window_view(values, size):
    return np.lib.stride_tricks.sliding_window_view(values, size, axis=0)


def minute_mean(values):
    windows = window_view(values, KPI_SECONDS)
    count = np.isfinite(windows).sum(-1)
    result = np.full_like(values, np.nan, dtype=np.float32)
    np.divide(np.nansum(windows, axis=-1, dtype=np.float64), count,
              out=result[KPI_SECONDS - 1:], where=count >= KPI_SECONDS * 0.8)
    return result


def port_events(oper):
    previous = np.concatenate((np.full_like(oper[:1], np.nan), oper[:-1]))
    valid = np.isfinite(oper) & np.isfinite(previous)
    down = (previous == 1) & (oper == 0)
    clear = (previous == 0) & (oper == 1)
    tick = np.arange(len(oper))[:, None]
    start = np.maximum.accumulate(np.where(down, tick, -1), axis=0)
    breaks = np.maximum.accumulate(np.where(~valid, tick, -1), axis=0)
    open_age = np.where(oper == 1, 0, np.where((oper == 0) & (start > breaks), tick - start, np.nan))
    closed_age = np.where(clear & (start > breaks), tick - start, np.nan)
    return np.where(valid, down, np.nan), np.where(valid, clear, np.nan), open_age, closed_age


def summarize_events(oper, events, seconds):
    down, clear, open_age, closed_age = events
    output = np.full((*oper.shape, len(EVENT_DEFS)), np.nan, dtype=np.float32)
    output[..., 0] = oper
    output[..., 3] = open_age
    for column, flags in ((1, down), (2, clear)):
        padded = np.pad(flags, ((seconds - 1, 0), (0, 0)), constant_values=np.nan)
        windows = window_view(padded, seconds)
        output[..., column] = np.where(np.isfinite(windows).any(-1), np.nansum(windows, axis=-1), np.nan)
    tick = np.arange(len(oper))[:, None]
    last_closed = np.maximum.accumulate(np.where(np.isfinite(closed_age), tick, -seconds), axis=0)
    recent = (last_closed >= 0) & (tick - last_closed < seconds)
    output[..., 4] = np.where(recent, np.take_along_axis(closed_age, last_closed.clip(min=0), axis=0), np.nan)
    return output


def observations(source, frames, state_column, port_columns, cpu_columns):
    edge = source['edge_features'][:frames]
    cpu = source['cpu_features'][:frames, :, cpu_columns]
    oper = edge[..., state_column]
    events = port_events(oper)
    edge_minute = minute_mean(edge[..., port_columns])
    edge_summary = np.concatenate((edge_minute, summarize_events(oper, events, KPI_SECONDS)), axis=-1)
    return {'edge': summarize_events(oper, events, EVENT_STEP_SECONDS)}, {
        'edge': edge_summary, 'cpu': minute_mean(cpu),
    }
