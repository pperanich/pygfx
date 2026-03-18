from types import SimpleNamespace

import pygfx as gfx

from pygfx.renderers.wgpu.engine.shared import stdinfo_uniform_type
from pygfx.renderers.wgpu.shaders.lineshader import LineShader
from pygfx.resources import Buffer
from pygfx.utils import array_from_shadertype


def _make_line(*, color_mode="uniform", colors=None, texcoords=None, map=None):
    kwargs = {
        "positions": [[0, 0, 0], [1, 0, 0], [2, 1, 0]],
    }
    if colors is not None:
        kwargs["colors"] = colors
    if texcoords is not None:
        kwargs["texcoords"] = texcoords

    geometry = gfx.Geometry(**kwargs)
    material = gfx.LineMaterial(color_mode=color_mode, map=map)
    return gfx.Line(geometry, material)


def _make_shared():
    return SimpleNamespace(
        uniform_buffer=Buffer(array_from_shadertype(stdinfo_uniform_type))
    )


def _make_fragment_output_code(write_pick):
    pick_field = "@location(1) pick: vec4<u32>," if write_pick else ""
    return f"""
    struct FragmentOutput {{
        @location(0) color: vec4<f32>,
        {pick_field}
    }};
    """


def _generate_wgsl(shader, line):
    shader.get_bindings_info(line, _make_shared(), None)
    return shader.generate_wgsl(
        fragment_output_code=_make_fragment_output_code(True),
        write_pick=True,
    )


def test_lineshader_injects_default_line_access_helpers():
    line = _make_line()
    shader = LineShader(line)

    wgsl = _generate_wgsl(shader, line)

    assert "fn gfx_map_node_index(i:i32) -> i32" in wgsl
    assert "fn gfx_load_node_position(i:i32) -> vec3<f32>" in wgsl
    assert "return load_s_positions(gfx_map_node_index(i));" in wgsl
    assert "var pos_m_prev = gfx_load_node_position(node_index_prev);" in wgsl
    assert "varyings.pick_idx = u32(gfx_pick_node_index(node_index));" in wgsl


def test_lineshader_routes_vertex_color_and_texcoord_access_through_helpers():
    vertex_line = _make_line(
        color_mode="vertex",
        colors=[[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]],
    )
    vertex_shader = LineShader(vertex_line)
    vertex_wgsl = _generate_wgsl(vertex_shader, vertex_line)

    assert "fn gfx_load_node_color(i:i32) -> vec4<f32>" in vertex_wgsl
    assert "let color_node = gfx_load_node_color(node_index);" in vertex_wgsl
    assert (
        "color_other = gfx_load_node_color(select(node_index_prev, node_index_next, vertex_num >= 4));"
        in vertex_wgsl
    )

    texcoord_line = _make_line(
        color_mode="vertex_map",
        texcoords=[[0.0], [0.5], [1.0]],
        map=gfx.cm.viridis,
    )
    texcoord_shader = LineShader(texcoord_line)
    texcoord_wgsl = _generate_wgsl(texcoord_shader, texcoord_line)

    assert "fn gfx_load_node_texcoord(i:i32) -> f32" in texcoord_wgsl
    assert "let texcoord_node = gfx_load_node_texcoord(node_index);" in texcoord_wgsl
    assert (
        "texcoord_other = gfx_load_node_texcoord(select(node_index_prev, node_index_next, vertex_num >= 4));"
        in texcoord_wgsl
    )


def test_lineshader_override_can_replace_line_access_helpers():
    class CustomLineShader(LineShader):
        def get_line_access_helpers(self) -> str:
            return """
            fn gfx_map_node_index(i:i32) -> i32 {
                return i + 1;
            }

            fn gfx_load_node_position(i:i32) -> vec3<f32> {
                return load_s_positions(gfx_map_node_index(i));
            }

            fn gfx_pick_node_index(i:i32) -> i32 {
                return gfx_map_node_index(i) + 10;
            }
            """

    line = _make_line()
    shader = CustomLineShader(line)

    wgsl = _generate_wgsl(shader, line)

    assert "return i + 1;" in wgsl
    assert "return gfx_map_node_index(i) + 10;" in wgsl
    assert "varyings.pick_idx = u32(gfx_pick_node_index(node_index));" in wgsl
