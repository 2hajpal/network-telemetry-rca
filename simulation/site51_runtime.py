"""Register the local experiment in the current process using NIKA's ISP renderer."""

from pathlib import Path
from unittest.mock import patch

from nika.net_env import net_env_pool
from nika.net_env.isp.kathara import lab

from common import SCENARIO


class Site51Lab(lab.Isp):
    def __init__(self, host_nodes, **kwargs):
        attach = lab.attach_traffic_stubs

        def attach_selected(plan, series, **options):
            return attach(plan, series, **(options | {"pop_node_ids": tuple(host_nodes)}))

        # The stock constructor attaches a stub to every device. Limit it here
        # without changing the installed renderer or other scenarios.
        with patch.object(lab, "attach_traffic_stubs", attach_selected):
            super().__init__(**kwargs)


def register(batch, config):
    path = str((Path(batch) / "network.xml").resolve())
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    net_env_pool._NET_ENV_SPECS[SCENARIO] = net_env_pool.NetEnvSpec(
        lab_name=SCENARIO,
        module=__name__,
        class_name="Site51Lab",
        tags=("frr", "isis", "link", "igp"),
        supported_backends=("kathara",),
        deploy_defaults=dict(
            topo=path, scenario_id=SCENARIO, host_nodes=config["hosts"], igp="isis",
            bgp_mode="none", metric_strategy="constant", constant_metric=10, device_profile="frr",
        ),
        benchmark_excluded=True,
    )
