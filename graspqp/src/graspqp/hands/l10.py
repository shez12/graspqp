import torch
from graspqp.core import HandModel

# L10 的 10 个主动关节（非 mimic）
L10_ACTUATED_JOINTS = [
    "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
    "index_mcp_roll", "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_roll", "ring_mcp_pitch",
    "pinky_mcp_roll", "pinky_mcp_pitch",
]

# mimic 关系（来自 robot.urdf）
MIMIC_MAP = {
    "thumb_mcp":  ("thumb_cmc_pitch", 1.3898, 0.0),
    "thumb_ip":   ("thumb_cmc_pitch", 1.508,  0.0),
    "index_pip":  ("index_mcp_pitch", 1.3462, 0.0),
    "index_dip":  ("index_mcp_pitch", 0.4616, 0.0),
    "middle_pip": ("middle_mcp_pitch", 1.3462, 0.0),
    "middle_dip": ("middle_mcp_pitch", 0.4616, 0.0),
    "ring_pip":   ("ring_mcp_pitch", 1.3462, 0.0),
    "ring_dip":   ("ring_mcp_pitch", 0.4616, 0.0),
    "pinky_pip":  ("pinky_mcp_pitch", 1.3462, 0.0),
    "pinky_dip":  ("pinky_mcp_pitch", 0.4616, 0.0),
}

def _expand_joint_angles(joint_angles: torch.Tensor, hand_model) -> dict:
    """(B, 10) actuated -> full joint dict for FK."""
    names = hand_model._actuated_joints_names
    th_dict = {n: joint_angles[..., i] for i, n in enumerate(names)}
    for mimic_joint, (master, mult, offset) in MIMIC_MAP.items():
        th_dict[mimic_joint] = th_dict[master] * mult + offset
    return th_dict

def _full_joint_tensor(joint_angles: torch.Tensor, hand_model) -> torch.Tensor:
    """Actuated joint angles -> full chain joint vector (incl. mimic)."""
    expanded = _expand_joint_angles(joint_angles, hand_model)
    names = hand_model.chain.get_joint_parameter_names()
    return torch.stack([expanded[n] for n in names], dim=-1)

def calculate_joints(joint_angles: torch.Tensor, hand_model):
    return hand_model.chain.forward_kinematics(_expand_joint_angles(joint_angles, hand_model))

def calculate_jacobian(joint_angles: torch.Tensor, hand_model):
    """Jacobian w.r.t. 10 actuated joints, folding mimic joints via chain rule."""
    full_th = _full_joint_tensor(joint_angles, hand_model)
    jac = hand_model.chain.jacobian(full_th)

    names = hand_model.chain.get_joint_parameter_names()
    actuated = hand_model._actuated_joints_names
    act_idx = {n: i for i, n in enumerate(actuated)}

    out = torch.zeros(*jac.shape[:-1], len(actuated), device=jac.device, dtype=jac.dtype)
    for i, name in enumerate(actuated):
        out[..., i] = jac[..., names.index(name)]

    for mimic_joint, (master, mult, _offset) in MIMIC_MAP.items():
        mi = names.index(mimic_joint)
        ai = act_idx[master]
        out[..., ai] = out[..., ai] + mult * jac[..., mi]

    return out

def getHandModel(device: str, asset_dir: str, **kwargs) -> HandModel:
    params = dict(
        mjcf_path=f"{asset_dir}/L10/robot.urdf",
        mesh_path=f"{asset_dir}/L10/meshes",
        contact_points_path=f"{asset_dir}/L10/contact_points.json",
        penetration_points_path=f"{asset_dir}/L10/penetration_points.json",
        device=device,
        n_surface_points=512,
        forward_axis="z",      # 先与 allegro 一致，Step 5 再调
        up_axis="x",
        grasp_axis="y",
        use_collision_if_possible=True,
        joint_filter=L10_ACTUATED_JOINTS,
        joint_calc_fnc=calculate_joints,
        jacobian_fnc=calculate_jacobian,
        default_state=torch.tensor(
            [
                0.8, 1.2, 0.25,   # thumb: opposition + partial flex
                0.0, 0.35,        # index
                0.35,             # middle
                0.0, 0.35,        # ring
                0.0, 0.35,        # pinky
            ],
            device=device,
        ),
    )
    params.update(kwargs)
    return HandModel(**params)