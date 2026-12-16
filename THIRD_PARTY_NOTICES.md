# Third-party notices

The [Dyna Taku model in MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku) is copyright (c) 2026 dyna robotics and distributed under [Apache-2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku/LICENSE). Its MJCF, meshes, textures and upstream documentation are fetched separately. The downloader retains the upstream license in `assets/dyna_taku/LICENSE`. See the upstream README for the original model lineage and contact approximations.

The workcell builder modifies a copy of the MJCF in memory. It fixes joints outside the right arm and gripper, changes the resting posture and arm servo gains, enables arm gravity compensation, excludes one adjacent shoulder contact and adds the tabletop, trays, blocks, cameras and lighting. The dashboard screenshot and simulation replay show this modified scene. The asset files on disk remain unchanged.

[MuJoCo](https://github.com/google-deepmind/mujoco) provides the physics engine and renderer. Python dependencies and the FFmpeg executable supplied by imageio-ffmpeg are installed separately under their own licenses. The MIT license in this repository covers original project code and learned parameters. Upstream names and marks belong to their respective owners.
