"""H180 FK and full motion-library acceptance checks."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
import torch
from supermimic.kinematics import G1Kinematics
from supermimic.motion import MotionLib
from supermimic.robot import mjcf_path, H180_DATA, G1_JOINT_NAMES

class H180Test(unittest.TestCase):
    def test_fk(self):
        kin = G1Kinematics('cpu', robot='h180')
        m = mujoco.MjModel.from_xml_path(mjcf_path('h180'))
        self.assertAlmostEqual(m.body_mass.sum(), 32.78755, places=4)
        self.assertEqual([m.joint(i).name for i in range(1,m.njnt)], G1_JOINT_NAMES)
        np.testing.assert_allclose(m.jnt_range[1:,0], kin.q_lo.numpy())
        rng = np.random.default_rng(0)
        for _ in range(20):
            d = mujoco.MjData(m)
            d.qpos[:3] = rng.normal(size=3)
            quat = rng.normal(size=4); quat /= np.linalg.norm(quat)
            d.qpos[3:7] = quat
            d.qpos[7:] = rng.uniform(m.jnt_range[1:,0],m.jnt_range[1:,1])
            mujoco.mj_forward(m,d)
            from supermimic.rotations import quat_to_mat
            t=lambda x: torch.tensor(x,dtype=torch.float32).unsqueeze(0)
            p,R,_,_ = kin.forward(t(d.qpos[:3]),quat_to_mat(t(quat)),t(np.zeros(3)),t(np.zeros(3)),t(d.qpos[7:]),t(np.zeros(29)))
            ids=[m.body(kin.body_names[i]).id for i in kin.tracked_idx]
            np.testing.assert_allclose(p[0].numpy(),d.xpos[ids],atol=1e-5)
            np.testing.assert_allclose(R[0].numpy(),d.xmat[ids].reshape(-1,3,3),atol=1e-5)

    def test_full_dataset(self):
        kin = G1Kinematics('cpu',robot='h180')
        lib = MotionLib.from_file('data/lafan_h180_10s-clipped.pkl',kin,'cpu')
        self.assertEqual(len(lib.names),862)
        self.assertEqual(lib.num_frames,430138)
        self.assertTrue((lib.clip_len == 499).all())
        self.assertTrue(torch.isfinite(lib.body_p).all())
        f,_=lib.goal_frames(lib.clip_end)
        self.assertTrue((f == lib.clip_end[:,None]).all())

if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
