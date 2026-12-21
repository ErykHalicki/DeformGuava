"""The URDF chains match the arms Genesis simulates: hand link pose relative to the base link on random joints."""
import numpy as np

from deform_guava.sim.franka import FRANKA_ARM
from deform_guava.sim.kinematics import Chain, rotation_error, transform, wxyz_to_mat
from deform_guava.sim.scene import SimSettings, ensure_init, to_np
from deform_guava.sim.yam import YAM_ARM


def test_chain_matches_genesis(n=20):
    import genesis as gs

    ensure_init(SimSettings().precision)
    rng = np.random.default_rng(0)
    for arm in (FRANKA_ARM, YAM_ARM):
        scene = gs.Scene(show_viewer=False)
        entity = scene.add_entity(arm.morph(SimSettings(), (0.4, 0.3, 0.1), (0.9239, 0.0, 0.0, 0.3827)))
        scene.build()
        chain = Chain(arm.urdf, arm.hand_link, arm.base_link)
        base, hand = entity.get_link(arm.base_link), entity.get_link(arm.hand_link)
        worst = np.zeros(2)
        for q in rng.uniform(arm.lower, arm.upper, size=(n, arm.n)):
            entity.set_qpos(np.concatenate([q, np.zeros(entity.n_dofs - arm.n)]))
            poses = [transform(wxyz_to_mat(to_np(link.get_quat()).reshape(-1)), to_np(link.get_pos()).reshape(-1))
                     for link in (base, hand)]
            T_sim = np.linalg.inv(poses[0]) @ poses[1]
            T_fk = chain.forward(q)
            err = (np.linalg.norm(T_sim[:3, 3] - T_fk[:3, 3]),
                   np.linalg.norm(rotation_error(T_fk[:3, :3], T_sim[:3, :3])))
            worst = np.maximum(worst, err)
        print(f"{arm.name}: max {1e3 * worst[0]:.3f} mm, {np.degrees(worst[1]):.3f} deg over {n} configs")
        assert worst[0] < 1e-3 and worst[1] < np.radians(0.5)


if __name__ == "__main__":
    test_chain_matches_genesis()
