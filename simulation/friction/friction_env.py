"""One-factor PushCube material intervention for pinned ManiSkill v3.0.1.

Only cube collision-material static/dynamic friction is scaled. Fresh materials
are configured before GPU initialization; no runtime physics mutation.
The intervention affects cube-table AND cube-robot contacts.
"""
from typing import Optional, Sequence

import numpy as np
import sapien
import sapien.physx as physx
import sapien.render

from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Actor


def _native(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, 'p') and hasattr(value, 'q'):
        return {'p': np.asarray(value.p).tolist(), 'q': np.asarray(value.q).tolist()}
    return np.asarray(value).tolist()


def _material_snapshot(material):
    result = {name: float(getattr(material, name)) for name in
              ['static_friction', 'dynamic_friction', 'restitution']}
    for name in ['friction_combine_mode', 'restitution_combine_mode']:
        if hasattr(material, name):
            result[name] = str(getattr(material, name))
    return result


def _body_of(obj):
    # Actor._objs contains entities, while Link._objs contains link components.
    if hasattr(obj, 'collision_shapes'):
        return obj
    return obj.find_component_by_type(physx.PhysxRigidBaseComponent)


def _body_snapshot(body):
    result = {'component_type': type(body).__name__}
    for name in ['mass', 'inertia', 'cmass_local_pose', 'linear_damping', 'angular_damping']:
        if hasattr(body, name):
            result[name] = _native(getattr(body, name))
    shapes = []
    for shape in body.collision_shapes:
        item = {'type': type(shape).__name__,
                'material': _material_snapshot(shape.physical_material)}
        for name in ['half_size', 'radius', 'half_length', 'local_pose',
                     'contact_offset', 'rest_offset']:
            if hasattr(shape, name):
                item[name] = _native(getattr(shape, name))
        shapes.append(item)
    result['collision_shapes'] = shapes
    return result


def _actor_snapshot(actor):
    return [_body_snapshot(_body_of(obj)) for obj in actor._objs]


def audit_env(env):
    """JSON-serializable, read-only material/body audit for stock or custom env."""
    base = env.unwrapped
    result = {
        'environment_class': type(base).__name__, 'num_envs': int(base.num_envs),
        'cube': _actor_snapshot(base.obj),
        'table': _actor_snapshot(base.table_scene.table),
        'robot': {link.name: _actor_snapshot(link) for link in base.agent.robot.links},
        'sim_freq': int(base.sim_freq), 'control_freq': int(base.control_freq),
        'material_combine_mode_note': (
            'Only report binding-exposed values. PhysX SDK default is average; '
            'effective contact coefficient is not measured by these scalar fields.'),
        'registered_state_actors': sorted(base.scene.state_dict_registry.actors),
        'registered_state_articulations': sorted(base.scene.state_dict_registry.articulations),
    }
    if hasattr(base, '_friction_multipliers'):
        result['cube_material_multipliers'] = base._friction_multipliers.tolist()
        result['nominal_cube_material'] = dict(base._nominal_cube_material)
        result['pre_gpu_material_isolation'] = dict(base._material_isolation_report)
        if base._material_strategy == 'late_material':
            result['cube_construction'] = ('stock_order_late_material_independent'
                if base._construction_independent_materials else 'stock_order_late_material_homogeneous')
        else:
            result['cube_construction'] = ('independent_per_environment_then_merge'
                if base._construction_independent_materials else 'stock_order_homogeneous_material')
        result['material_strategy'] = base._material_strategy
        result['retained_unused_material_padding_count'] = base._material_padding_count
        result['unused_head_material_padding'] = dict(base._head_material_padding_report)
        result['active_material_refresh'] = dict(base._material_refresh_report)
    return result


@register_env('PushCubeFriction-v1', max_episode_steps=50)
class PushCubeFrictionEnv(PushCubeEnv):
    def __init__(self, *args, friction_scale: float = 1.0,
                 friction_scales: Optional[Sequence[float]] = None,
                 run_isolation_audit: bool = True,
                 independent_materials: bool = False,
                 material_strategy: str = 'late_material',
                 material_padding_count: int = 0,
                 material_refresh: bool = False,
                 material_roundtrip: bool = False,
                 material_head_padding_count: int = 1, **kwargs):
        self._requested_friction_scale = float(friction_scale)
        self._requested_friction_scales = (None if friction_scales is None else
                                            np.asarray(friction_scales, dtype=float))
        self._run_isolation_audit = bool(run_isolation_audit)
        self._construction_independent_materials = bool(
            independent_materials or friction_scales is not None)
        assert material_strategy in ['builder_material', 'late_material']
        self._material_strategy = material_strategy
        assert isinstance(material_padding_count, int) and material_padding_count >= 0
        self._material_padding_count = material_padding_count
        self._material_refresh = bool(material_refresh)
        self._material_roundtrip = bool(material_roundtrip)
        assert isinstance(material_head_padding_count, int) and material_head_padding_count >= 0
        self._material_head_padding_count = material_head_padding_count
        super().__init__(*args, **kwargs)

    def _load_scene(self, options):
        if self._material_strategy == 'late_material':
            return self._load_scene_late_material(options)
        # Same construction as upstream PushCube._load_scene, except independent
        # cube materials/actors. Preserve mass, geometry, target, state keys.
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        multipliers = (np.full(self.num_envs, self._requested_friction_scale)
                       if self._requested_friction_scales is None else
                       self._requested_friction_scales.copy())
        assert multipliers.shape == (self.num_envs,), multipliers.shape
        assert np.isfinite(multipliers).all() and (multipliers >= 0).all()
        self._friction_multipliers = multipliers
        nominal = self.sim_config.default_materials_config
        self._nominal_cube_material = {
            'static_friction': float(nominal.static_friction),
            'dynamic_friction': float(nominal.dynamic_friction),
            'restitution': float(nominal.restitution),
        }
        self._allocate_head_material_padding()
        cube_actors, self._cube_materials = [], []
        build_multipliers = (multipliers if self._construction_independent_materials
                             else multipliers[:1])
        for index, multiplier in enumerate(build_multipliers):
            material = physx.PhysxMaterial(
                static_friction=float(nominal.static_friction * multiplier),
                dynamic_friction=float(nominal.dynamic_friction * multiplier),
                restitution=float(nominal.restitution))
            self._cube_materials.append(material)
            builder = self.scene.create_actor_builder()
            if self._construction_independent_materials:
                builder.set_scene_idxs([index])
            builder.add_box_collision(half_size=[self.cube_half_size] * 3,
                                      material=material)
            builder.add_box_visual(
                half_size=[self.cube_half_size] * 3,
                material=sapien.render.RenderMaterial(
                    base_color=np.array([12, 42, 160, 255]) / 255))
            builder.set_initial_pose(sapien.Pose(p=[0, 0, self.cube_half_size]))
            actor = builder.build(name=(f'cube_material_env_{index}'
                if self._construction_independent_materials else 'cube'))
            if self._construction_independent_materials:
                self.remove_from_state_dict_registry(actor)
            cube_actors.append(actor)
        if self._construction_independent_materials:
            self.obj = Actor.merge(cube_actors, name='cube')
            self.add_to_state_dict_registry(self.obj)
        else:
            self.obj = cube_actors[0]
            self._cube_materials *= self.num_envs
        self.goal_region = actors.build_red_white_target(
            self.scene, radius=self.goal_radius, thickness=1e-5,
            name='goal_region', add_collision=False, body_type='kinematic',
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]))
        self._material_refresh_report = self._refresh_active_materials()
        self._material_isolation_report = self._check_isolation()
        self._retain_material_padding()

    def _load_scene_late_material(self, options):
        # Engineering repair candidate: build the COMPLETE upstream scene first,
        # then replace shape material references before GPU initialization. This
        # preserves all stock body/entity/shape construction ordering for every k.
        # It is applied identically at k=1 and every nonnominal condition.
        super()._load_scene(options)
        multipliers = (np.full(self.num_envs, self._requested_friction_scale)
                       if self._requested_friction_scales is None else
                       self._requested_friction_scales.copy())
        assert multipliers.shape == (self.num_envs,), multipliers.shape
        assert np.isfinite(multipliers).all() and (multipliers >= 0).all()
        self._friction_multipliers = multipliers
        nominal = self.sim_config.default_materials_config
        self._nominal_cube_material = {
            'static_friction': float(nominal.static_friction),
            'dynamic_friction': float(nominal.dynamic_friction),
            'restitution': float(nominal.restitution),
        }
        self._allocate_head_material_padding()
        self._cube_materials = []
        shared_material = None
        for index, obj in enumerate(self.obj._objs):
            if self._construction_independent_materials or shared_material is None:
                shared_material = physx.PhysxMaterial(
                    static_friction=float(nominal.static_friction * multipliers[index]),
                    dynamic_friction=float(nominal.dynamic_friction * multipliers[index]),
                    restitution=float(nominal.restitution))
            body = _body_of(obj)
            assert len(body.collision_shapes) == 1
            for shape in body.collision_shapes:
                shape.physical_material = shared_material
            self._cube_materials.append(shared_material)
        assert len(self._cube_materials) == self.num_envs
        self._material_refresh_report = self._refresh_active_materials()
        self._material_isolation_report = self._check_isolation()
        self._retain_material_padding()

    def _allocate_head_material_padding(self):
        # Engineering candidate for the empirically isolated FIRST active clone
        # discrepancy. Allocate unused head entries before all active clones;
        # retain their history and old cube material refs across reconfiguration
        # so allocator reuse cannot immediately recycle the reserved head slot.
        count = self._material_head_padding_count
        if count == 0:
            self._head_material_padding_report = {'configured_count': 0,
                                                  'status': 'not_requested'}
            return
        if not hasattr(self, '_head_material_padding_history'):
            self._head_material_padding_history = []
            self._retired_cube_material_refs = []
        retained_ids = {id(value) for value in self._retired_cube_material_refs}
        for material in getattr(self, '_cube_materials', []):
            if id(material) not in retained_ids:
                self._retired_cube_material_refs.append(material)
                retained_ids.add(id(material))
        nominal = self.sim_config.default_materials_config
        current = [physx.PhysxMaterial(
            static_friction=float(nominal.static_friction),
            dynamic_friction=float(nominal.dynamic_friction),
            restitution=float(nominal.restitution)) for _ in range(count)]
        self._head_material_padding_history.extend(current)
        self._head_material_padding_report = {
            'configured_count': count, 'status': 'allocated_before_active_clones',
            'total_retained_unused_head_materials': len(self._head_material_padding_history),
            'retired_cube_materials_retained_against_handle_reuse': len(self._retired_cube_material_refs),
            'assigned_to_any_shape': False,
            'active_scalar_parameter_changes': False,
        }

    def _refresh_active_materials(self):
        if not self._material_refresh and not self._material_roundtrip:
            return {'status': 'not_requested'}
        seen = set()
        for material in self._cube_materials:
            if id(material) in seen:
                continue
            seen.add(id(material))
            original = _material_snapshot(material)
            if self._material_roundtrip:
                material.static_friction = original['static_friction'] + 0.1234567
                material.static_friction = original['static_friction']
            if self._material_refresh:
                for name in ['static_friction', 'dynamic_friction', 'restitution']:
                    setattr(material, name, original[name])
            assert _material_snapshot(material) == original, 'Same-value material refresh changed a field'
        return {'status': 'completed_before_gpu_initialization',
                'unique_active_materials': len(seen),
                'setters_per_material': (2 if self._material_roundtrip else 0) +
                                        (3 if self._material_refresh else 0),
                'final_scalar_parameter_changes': False,
                'same_value_refresh': self._material_refresh,
                'static_roundtrip': self._material_roundtrip,
                'temporary_static_increment': 0.1234567 if self._material_roundtrip else 0,
                'method': 'Optional static-friction sentinel excursion and exact restore; optional same-value static/dynamic/restitution setters; all before GPU initialization'}

    def _retain_material_padding(self):
        # Engineering workaround candidate for observed last-active-material
        # GPU response differences. These materials are NEVER assigned to any
        # shape, and all active physical parameters remain unchanged. Keep old
        # padding alive while allocating replacements to avoid immediate reuse
        # of the previous tail handle across scene reconfigurations.
        nominal = self.sim_config.default_materials_config
        previous_padding = getattr(self, '_unused_material_padding_refs', [])
        new_padding = [physx.PhysxMaterial(
            static_friction=float(nominal.static_friction),
            dynamic_friction=float(nominal.dynamic_friction),
            restitution=float(nominal.restitution))
            for _ in range(self._material_padding_count)]
        self._unused_material_padding_refs = new_padding
        del previous_padding

    def _check_isolation(self):
        if not self._run_isolation_audit:
            return {'status': 'not_requested'}
        if not self._construction_independent_materials:
            return {'status': 'not_applicable_homogeneous_condition',
                    'explanation': 'Identical scale is deliberately shared using the stock actor build order; independent per-scene materials are audited in the heterogeneous engineering probe.'}
        # This is still before scene._setup(enable_gpu=True). Retained references
        # plus sentinel re-reading check underlying behavior, not just id().
        other_materials = []
        for actor in [self.table_scene.table] + list(self.agent.robot.links):
            for obj in actor._objs:
                body = _body_of(obj)
                other_materials.extend(shape.physical_material for shape in body.collision_shapes)
        other_static = np.array([mat.static_friction for mat in other_materials])
        cube_static = np.array([mat.static_friction for mat in self._cube_materials])
        for changed_index, material in enumerate(self._cube_materials):
            original = float(material.static_friction)
            sentinel = original + 0.1234567
            try:
                material.static_friction = sentinel
                expected = cube_static.copy()
                expected[changed_index] = sentinel
                actual = [mat.static_friction for mat in self._cube_materials]
                assert np.allclose(actual, expected, rtol=0, atol=1e-6), (
                    'Cube materials are not isolated', changed_index)
                assert np.allclose([mat.static_friction for mat in other_materials],
                                   other_static, rtol=0, atol=1e-6), (
                    'Cube mutation affected table/robot material', changed_index)
            finally:
                material.static_friction = original
        assert np.allclose([mat.static_friction for mat in self._cube_materials],
                           cube_static, rtol=0, atol=1e-6)
        return {'status': 'passed', 'before_gpu_initialization': True,
                'cube_mutation_checks': len(self._cube_materials),
                'other_material_read_checks_per_mutation': len(other_materials),
                'sentinel_absolute_increment': 0.1234567,
                'all_cube_materials_restored': True,
                'material_identity_note': 'All retained cube materials tested through reversible static-friction sentinel mutation'}
