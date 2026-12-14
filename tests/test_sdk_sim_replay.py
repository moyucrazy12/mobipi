"""Protect the SDK replay's simulator boundary and input limits."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from rby1_mobipi.real.sdk_sim_replay import measured_motion, read_proposal, simulator_address


def test_sdk_endpoint_requires_running_official_loopback_container():
    record = dict(State=dict(Running=True), Config=dict(Image="rainbowroboticsofficial/rby1-sim:test"),
                  HostConfig=dict(NetworkMode="bridge"),
                  NetworkSettings=dict(Ports={"50051/tcp": [dict(HostIp="127.0.0.1", HostPort="55051")]}))
    with patch("rby1_mobipi.real.sdk_sim_replay.subprocess.run") as inspect:
        inspect.return_value.stdout = json.dumps([record])
        assert simulator_address("sdk-sim") == "127.0.0.1:55051"
        assert inspect.call_args.args[0][1:3] == ["--host", "unix:///var/run/docker.sock"]
        for invalid in (
                {**record, "Config": {"Image": "not-the-simulator"}},
                {**record, "State": {"Running": False}},
                {**record, "HostConfig": {"NetworkMode": "host"}},
                {**record, "NetworkSettings": {"Ports": {"50051/tcp": [{"HostIp": "0.0.0.0", "HostPort": "55051"}]}}},
        ):
            inspect.return_value.stdout = json.dumps([invalid])
            with pytest.raises(ValueError):
                simulator_address("sdk-sim")


@pytest.mark.parametrize("delta", [None, [True, 0], ["0.005", 0], [.011, 0], [0, .04], [float("nan"), 0], [0, 0]])
def test_sdk_rejects_invalid_proposal(tmp_path, delta):
    path = tmp_path / "refinement.json"
    path.write_text(json.dumps(dict(mode="dry_run", stop_reason="dry_run_proposal",
                                    iterations=[dict(proposed_forward_m_yaw_rad=delta)])))
    with pytest.raises(ValueError):
        read_proposal(path)


def test_sdk_accepts_bounded_proposal_and_measures_in_initial_base_frame(tmp_path):
    path = tmp_path / "refinement.json"
    path.write_text(json.dumps(dict(mode="dry_run", stop_reason="dry_run_proposal",
                                    iterations=[dict(proposed_forward_m_yaw_rad=[.006, -.02])])))
    np.testing.assert_array_equal(read_proposal(path), [.006, -.02])
    start = np.array([[0, -1., 1.], [1., 0, 2.], [0, 0, 1.]])
    end = start.copy()
    end[1, 2] += .005
    np.testing.assert_allclose(measured_motion(start, end), [.005, 0., 0.])
