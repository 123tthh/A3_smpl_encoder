"""Size the PhysX contact patch buffer for large A3 simulation batches."""


def scale_patch_limit(scene_cfg):
    # The upstream 4096-environment scene has 327680 patches (80 per robot).
    n = int(scene_cfg.scene.num_envs)
    physx = scene_cfg.sim.physx
    physx.gpu_max_rigid_patch_count = max(physx.gpu_max_rigid_patch_count, 80 * n)
    print(
        f"[a3-scene] envs={n} rigid_patches={physx.gpu_max_rigid_patch_count}",
        flush=True,
    )
    return scene_cfg


def make_scene(**kwargs):
    # Isaac must already be initialized when importing the upstream scene.
    from gear_sonic.envs.manager_env.modular_tracking_env_cfg import (
        ModularTrackingEnvCfg,
    )

    return scale_patch_limit(ModularTrackingEnvCfg(**kwargs))
