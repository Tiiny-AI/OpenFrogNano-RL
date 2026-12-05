import pytest

from molt.trainer.placement import (
    annotate_resource_bundles,
    validate_role_resource_cluster,
    validate_role_resource_names,
)


def _node(address, gpu=8, **resources):
    return {"Alive": True, "NodeManagerAddress": address, "Resources": {"GPU": gpu, **resources}}


def test_explicit_node_roles_reuse_live_cluster_without_custom_labels():
    nodes = [_node('10.0.0.'+str(i), **{'node:10.0.0.'+str(i): 1}) for i in (7,8,9,10)]
    kwargs = dict(vllm_required_gpus=24, vllm_required_units=24,
                  vllm_bundle_gpus=4, vllm_bundle_units=4, fsdp_required_gpus=8, fsdp_required_units=8)
    inference = 'nodes:10.0.0.8,10.0.0.9,10.0.0.10'
    validate_role_resource_cluster(nodes, inference, 'nodes:10.0.0.7', **kwargs)
    bundles = annotate_resource_bundles([{'GPU':4} for _ in range(6)], inference, 4)
    assert [next(k for k in b if k.startswith('node:')) for b in bundles] == [
        'node:10.0.0.8', 'node:10.0.0.8', 'node:10.0.0.9',
        'node:10.0.0.9', 'node:10.0.0.10', 'node:10.0.0.10']
    assert all(b['GPU']==4 and sum(v for k,v in b.items() if k.startswith('node:'))==0.001 for b in bundles)
    with pytest.raises(RuntimeError, match='every explicitly selected'):
        validate_role_resource_cluster(nodes[:-1], inference, 'nodes:10.0.0.7', **kwargs)
    with pytest.raises(RuntimeError, match='both'):
        validate_role_resource_cluster(nodes, inference, 'nodes:10.0.0.8', **kwargs)
    with pytest.raises(RuntimeError, match='cannot fit'):
        validate_role_resource_cluster(nodes, inference, 'nodes:10.0.0.7', **{**kwargs,'fsdp_required_gpus':16})


def test_role_names_are_optional_but_must_be_configured_together():
    assert not validate_role_resource_names(None, None)
    assert validate_role_resource_names("molt_vllm", "molt_fsdp")

    with pytest.raises(ValueError, match="set together"):
        validate_role_resource_names("molt_vllm", None)


def test_role_names_reject_duplicates_and_builtin_resources():
    with pytest.raises(ValueError, match="different"):
        validate_role_resource_names("molt", "molt")
    with pytest.raises(ValueError, match="custom names"):
        validate_role_resource_names("GPU", "molt_fsdp")


def test_single_explicit_node_supports_two_training_and_six_rollout_gpus():
    selector = "nodes:10.0.0.7"
    assert validate_role_resource_names(selector, selector)
    node = _node("10.0.0.7", **{"node:10.0.0.7": 1})
    kwargs = dict(vllm_required_gpus=6, vllm_required_units=6,
                  vllm_bundle_gpus=2, vllm_bundle_units=2,
                  fsdp_required_gpus=2, fsdp_required_units=2)
    validate_role_resource_cluster([node], selector, selector, **kwargs)
    for bundles in ([{"GPU": 2}] * 3, [{"GPU": 1}] * 2):
        actual = annotate_resource_bundles(bundles, selector, 1)
        assert [b["GPU"] for b in actual] == [b["GPU"] for b in bundles]
        assert all(b["node:10.0.0.7"] == 0.001 for b in actual)
    with pytest.raises(RuntimeError, match="both roles together"):
        validate_role_resource_cluster([node], selector, selector,
                                       **{**kwargs, "fsdp_required_gpus": 3, "fsdp_required_units": 3})
    with pytest.raises(RuntimeError, match="every explicitly selected"):
        validate_role_resource_cluster([{**node, "Alive": False}], selector, selector, **kwargs)


def test_shared_multinode_selectors_remain_rejected():
    selector = "nodes:10.0.0.7,10.0.0.8"
    with pytest.raises(ValueError, match="different"):
        validate_role_resource_names(selector, selector)


def test_annotate_resource_bundles_preserves_legacy_and_bundle_order():
    bundles = [{"GPU": 8}, {"GPU": 1}]
    assert annotate_resource_bundles(bundles, None, 1) is bundles
    assert annotate_resource_bundles(bundles, "molt_vllm", 2) == [
        {"GPU": 8, "molt_vllm": 2},
        {"GPU": 1, "molt_vllm": 2},
    ]


def test_role_cluster_validation_accepts_separate_eight_gpu_nodes():
    validate_role_resource_cluster(
        [_node("rollout", molt_vllm=8), _node("train", molt_fsdp=8)],
        "molt_vllm",
        "molt_fsdp",
        vllm_required_gpus=8,
        vllm_required_units=8,
        vllm_bundle_gpus=8,
        vllm_bundle_units=8,
        fsdp_required_gpus=8,
        fsdp_required_units=8,
    )


def test_role_cluster_validation_rejects_mixed_role_node():
    with pytest.raises(RuntimeError, match="both"):
        validate_role_resource_cluster(
            [_node("mixed", molt_vllm=8, molt_fsdp=8)],
            "molt_vllm",
            "molt_fsdp",
            vllm_required_gpus=8,
            vllm_required_units=8,
            vllm_bundle_gpus=8,
            vllm_bundle_units=8,
            fsdp_required_gpus=8,
            fsdp_required_units=8,
        )


def test_role_cluster_validation_reports_missing_resource():
    with pytest.raises(RuntimeError, match="molt_fsdp"):
        validate_role_resource_cluster(
            [_node("rollout", molt_vllm=8)],
            "molt_vllm",
            "molt_fsdp",
            vllm_required_gpus=8,
            vllm_required_units=8,
            vllm_bundle_gpus=8,
            vllm_bundle_units=8,
            fsdp_required_gpus=8,
            fsdp_required_units=8,
        )


def test_role_cluster_validation_rejects_insufficient_bundle_capacity():
    with pytest.raises(RuntimeError, match="insufficient capacity|fit one placement bundle"):
        validate_role_resource_cluster(
            [_node("rollout", gpu=4, molt_vllm=4), _node("train", molt_fsdp=8)],
            "molt_vllm",
            "molt_fsdp",
            vllm_required_gpus=8,
            vllm_required_units=8,
            vllm_bundle_gpus=8,
            vllm_bundle_units=8,
            fsdp_required_gpus=8,
            fsdp_required_units=8,
        )
