//! Frosted glass under a vibrant header: what egui has already drawn beneath
//! a rectangle is blurred in place, as macOS blurs content scrolling under a
//! toolbar. egui has no blur of its own, so this is an OpenGL paint callback
//! that runs just before the header is drawn over it.
//!
//! The region is copied sharp, then at half its size and lightly blurred
//! (`clear`), then at a quarter and blurred deeply (`deep`). The header eases
//! through the three from its top to its bottom `fade`, so the messages do not
//! stop at a line; a pane of [`liquid`] glass is deep in its middle and clear
//! at its rim, where the bending shows. Callers keep the frost within the
//! header, as macOS does.

use std::sync::{Arc, Mutex};

use eframe::egui_glow;
use eframe::glow::{self, HasContext};

/// How much smaller each blurred copy is than the one before it. Twice only:
/// a linear blit averages every pixel then, where a larger step skips some and
/// shimmers as the messages scroll.
const DOWNSCALE: i32 = 2;
/// Horizontal and vertical passes over the deep copy at one pixel per point.
/// A blur widens with the square root of its passes, so they grow with the
/// square of the scale and the glass is as deep on every display.
const DEEP_PASSES: f32 = 2.0;
const MOST_DEEP_PASSES: u32 = 8;

fn deep_passes(scale: f32) -> u32 {
    ((DEEP_PASSES * scale * scale).round() as u32).clamp(1, MOST_DEEP_PASSES)
}

/// How much more saturated the blur is than what it covers, as glass that
/// gathers the colours behind it.
const SATURATION: f32 = 1.3;

/// A paint callback that frosts `rect`, the bottom `fade` points easing from
/// blurred to sharp.
pub fn shape(rect: egui::Rect, fade: f32) -> egui::Shape {
    egui::Shape::Callback(egui::PaintCallback {
        rect,
        callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
            let fade = (fade * info.pixels_per_point).round() as i32;
            let gl = painter.gl();
            let mut glass = GLASS.lock().unwrap_or_else(|p| p.into_inner());
            // A window made anew has a new context; the old one took its
            // objects with it. A context that cannot frost is asked once.
            if is_stale(glass.as_ref().map(|(made_for, _)| made_for), gl) {
                // SAFETY: called on the painting thread with its context current.
                *glass = Some((Arc::clone(gl), unsafe { Glass::new(gl) }));
            }
            if let Some((_, Some(glass))) = glass.as_mut() {
                // SAFETY: as above.
                unsafe { glass.frost(gl, &info, fade) };
            }
        })),
    })
}

/// How far beyond its rectangle a liquid pane reads and draws: its rim gathers
/// the light just outside it, and its shadow falls there.
pub(crate) const PAD: f32 = 24.0;
/// Target sets kept for panes of different sizes before the oldest goes.
const PANES: usize = 16;

/// A pane of liquid glass over `rect`: what egui has drawn beneath it is
/// frosted, bent inward at the rounded rim as by a thick convex lens, split a
/// little into its colours there, and tinted with `tint`, more so where what
/// shows through would drown the words on it. A specular line and the colours
/// around it light the rim, and a soft shadow of strength `shadow` lifts it.
/// It cannot see past the window: only what ZapFast itself drew shows through.
pub fn liquid(rect: egui::Rect, radius: f32, tint: egui::Color32, shadow: f32) -> egui::Shape {
    egui::Shape::Callback(egui::PaintCallback {
        rect: rect.expand(PAD),
        callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            let mut glass = GLASS.lock().unwrap_or_else(|p| p.into_inner());
            if is_stale(glass.as_ref().map(|(made_for, _)| made_for), gl) {
                // SAFETY: called on the painting thread with its context current.
                *glass = Some((Arc::clone(gl), unsafe { Glass::new(gl) }));
            }
            if let Some((_, Some(glass))) = glass.as_mut() {
                let pane = Pane {
                    rect,
                    radius,
                    tint,
                    shadow,
                };
                // SAFETY: as above.
                unsafe { glass.lens(gl, &info, &pane) };
            }
        })),
    })
}

/// One pane of liquid glass, in points.
struct Pane {
    rect: egui::Rect,
    radius: f32,
    tint: egui::Color32,
    shadow: f32,
}

/// Whether objects made for `made_for` cannot be used with `context`. The
/// `Arc` is compared, not its address: holding it keeps a closed window's
/// context from being replaced at the same address, which reused its dead
/// framebuffers on a window reopened from the tray (#638).
fn is_stale<T>(made_for: Option<&Arc<T>>, context: &Arc<T>) -> bool {
    made_for.is_none_or(|made_for| !Arc::ptr_eq(made_for, context))
}

/// The objects for the current context, kept with it, or nothing where it
/// cannot run them.
static GLASS: Mutex<Option<(Arc<glow::Context>, Option<Glass>)>> = Mutex::new(None);

/// The programs, and the copies the header and each size of pane blur.
/// Uniform locations are looked up once, when the programs are made: asking
/// the driver for them on every pane of every frame was work the scroll paid
/// for sixty times a second.
struct Glass {
    blur: glow::Program,
    compose: glow::Program,
    liquid: glow::Program,
    vao: glow::VertexArray,
    header: Layers,
    panes: Vec<((i32, i32), Layers)>,
    blur_texture: Option<glow::UniformLocation>,
    blur_step: Option<glow::UniformLocation>,
    compose_sharp: Option<glow::UniformLocation>,
    compose_clear: Option<glow::UniformLocation>,
    compose_deep: Option<glow::UniformLocation>,
    compose_fade: Option<glow::UniformLocation>,
    compose_saturation: Option<glow::UniformLocation>,
    liquid_sharp: Option<glow::UniformLocation>,
    liquid_clear: Option<glow::UniformLocation>,
    liquid_deep: Option<glow::UniformLocation>,
    liquid_size: Option<glow::UniformLocation>,
    liquid_rect: Option<glow::UniformLocation>,
    liquid_radius: Option<glow::UniformLocation>,
    liquid_scale: Option<glow::UniformLocation>,
    liquid_shadow: Option<glow::UniformLocation>,
    liquid_tint: Option<glow::UniformLocation>,
}

/// One region of the screen: sharp, lightly blurred at half its size, and
/// deeply at a quarter. Each blurred copy has a second target to pass through.
struct Layers {
    sharp: Target,
    clear: [Target; 2],
    deep: [Target; 2],
}

struct Target {
    texture: glow::Texture,
    framebuffer: glow::Framebuffer,
    size: (i32, i32),
}

const VERTEX: &str = r"
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

/// Nine taps folded into five linear samples.
const BLUR: &str = r"
uniform sampler2D u_texture;
uniform vec2 u_step;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec2 near = u_step * 1.3846153846;
    vec2 far = u_step * 3.2307692308;
    o_color = texture(u_texture, v_uv) * 0.2270270270
        + (texture(u_texture, v_uv + near) + texture(u_texture, v_uv - near)) * 0.3162162162
        + (texture(u_texture, v_uv + far) + texture(u_texture, v_uv - far)) * 0.0702702703;
}
";

const COMPOSE: &str = r"
uniform sampler2D u_sharp;
uniform sampler2D u_clear;
uniform sampler2D u_deep;
uniform float u_fade;
uniform float u_saturation;
in vec2 v_uv;
out vec4 o_color;
void main() {
    float frost = u_fade > 0.0 ? clamp(v_uv.y / u_fade, 0.0, 1.0) : 1.0;
    // The blur itself deepens toward the top, rather than fading in over it.
    vec4 blur = mix(texture(u_clear, v_uv), texture(u_deep, v_uv), smoothstep(0.3, 0.9, frost));
    float luma = dot(blur.rgb, vec3(0.2126, 0.7152, 0.0722));
    // Colours are premultiplied, so they stay within their alpha.
    blur.rgb = clamp(mix(vec3(luma), blur.rgb, u_saturation), 0.0, blur.a);
    o_color = mix(texture(u_sharp, v_uv), blur, smoothstep(0.0, 0.45, frost));
}
";

/// Positions are in the captured region's pixels, y up. The output replaces
/// what was there, premultiplied, so outside the pane it is the sharp copy
/// under the shadow.
const LIQUID: &str = r"
uniform sampler2D u_sharp;
uniform sampler2D u_clear;
uniform sampler2D u_deep;
uniform vec2 u_size;
uniform vec4 u_rect;
uniform float u_radius;
uniform float u_scale;
uniform float u_shadow;
uniform vec4 u_tint;
in vec2 v_uv;
out vec4 o_color;

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

float outline(vec2 p) {
    vec2 q = abs(p) - u_rect.zw + u_radius;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - u_radius;
}

void main() {
    vec2 px = v_uv * u_size;
    vec2 p = px - u_rect.xy;
    float d = outline(p);
    vec4 under = texture(u_sharp, v_uv);
    // Past the shadow's reach, which the padding around the pane bounds, the
    // sharp copy already holds the answer.
    if (d > 24.0 * u_scale) {
        o_color = under;
        return;
    }
    // A wide soft shadow below, and a tight one where the pane touches.
    float wide = 1.0 - smoothstep(-6.0 * u_scale, 18.0 * u_scale, outline(p + vec2(0.0, 5.0 * u_scale)));
    float tight = 1.0 - smoothstep(0.0, 3.0 * u_scale, outline(p + vec2(0.0, u_scale)));
    float shade = u_shadow * (0.8 * wide * wide + 0.35 * tight);
    vec4 outside = vec4(under.rgb * (1.0 - shade), under.a + (1.0 - under.a) * shade);
    float cover = clamp(0.5 - d, 0.0, 1.0);
    if (cover <= 0.0) {
        o_color = outside;
        return;
    }
    vec2 e = vec2(1.0, 0.0);
    vec2 n = vec2(outline(p + e.xy) - outline(p - e.xy), outline(p + e.yx) - outline(p - e.yx));
    n = length(n) > 0.0001 ? normalize(n) : vec2(0.0, 1.0);

    // The rim is a convex squircle, y = (1 - x^4)^(1/4), which meets the flat
    // middle without a visible crease. Snell's law through its slope says how
    // far inside the pane the light seen at each point comes from.
    float bevel = min(0.8 * min(u_rect.z, u_rect.w), 16.0 * u_scale);
    float x = clamp(1.0 + d / bevel, 0.0, 0.995);
    vec2 shift = vec2(0.0);
    float rim = 0.0;
    // In the flat middle x is 0, the rim is level, and the shift is none of
    // the costly curves below: they are only for the bent edge.
    if (x > 0.0) {
        float x4 = x * x * x * x;
        float height = pow(1.0 - x4, 0.25);
        float slope = x * x * x / pow(1.0 - x4, 0.75);
        float angle = atan(slope);
        float bent = angle - asin(sin(angle) / 1.5);
        shift = -n * tan(bent) * (height + 0.35) * bevel;
        rim = smoothstep(0.35, 1.0, x);
    }

    // Clearer at the rim, where the bending should be seen, and split there
    // into its colours.
    float depth = mix(1.0, 0.25, rim);
    vec3 glass = vec3(0.0);
    float alpha = 0.0;
    for (int i = 0; i < 3; i++) {
        vec2 uv = (px + shift * (1.0 + float(i - 1) * 0.12)) / u_size;
        vec4 seen = mix(texture(u_clear, uv), texture(u_deep, uv), depth);
        glass[i] = seen[i];
        alpha += seen.a / 3.0;
    }
    float luma = dot(glass, LUMA);
    glass = clamp(mix(vec3(luma), glass, 1.35), 0.0, alpha);

    // Words on the pane are light on a dark tint and dark on a light one. The
    // nearer what shows through comes to them, the more of the tint it takes.
    float tone = dot(u_tint.rgb, LUMA) / max(u_tint.a, 0.001);
    float behind = dot(texture(u_deep, v_uv).rgb, LUMA);
    float clash = smoothstep(0.1, 0.6, abs(behind - tone));
    float strength = mix(u_tint.a, 1.0, 0.6 * clash);
    vec3 tint = u_tint.rgb / max(u_tint.a, 0.001) * strength;
    glass = tint + glass * (1.0 - strength);
    alpha = strength + alpha * (1.0 - strength);

    // The rim gathers the colours just outside the pane.
    vec3 around = texture(u_deep, (px + n * 10.0 * u_scale) / u_size).rgb;
    around = max(mix(vec3(dot(around, LUMA)), around, 1.8), 0.0);
    float gather = rim * rim * 0.3;
    glass += around * gather * (1.0 - glass);

    // Light from the top left: a thin line on the rim facing it, a weaker one
    // where it leaves at the bottom right, and a glow just inside both.
    float facing = dot(n, normalize(vec2(-0.5, 0.87)));
    float lit = pow(max(facing, 0.0), 2.0) + 0.55 * pow(max(-facing, 0.0), 3.0);
    float line = 1.0 - smoothstep(0.4 * u_scale, 1.5 * u_scale, -d);
    float glow = exp(d / (3.5 * u_scale));
    float shine = line * (0.1 + 0.6 * lit) + glow * 0.12 * lit;
    // A faint sheen over the upper half.
    shine += 0.03 * smoothstep(-u_rect.w, u_rect.w, p.y);
    // The side turned from the light is a little darker, which gives it depth.
    float dim = glow * 0.14 * max(-facing, 0.0) * (1.0 - line);
    glass *= 1.0 - dim;
    glass += shine * (1.0 - glass);
    alpha += shine * (1.0 - alpha);

    // Half a step of noise, or the deep blur shows bands on dark colours.
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    glass = clamp(glass + (noise - 0.5) / 255.0, 0.0, 1.0);
    o_color = mix(outside, vec4(glass, max(alpha, max(glass.r, max(glass.g, glass.b)))), cover);
}
";

impl Glass {
    /// The programs and an empty vertex array, or nothing where the context
    /// cannot run them; the header then goes without the blur.
    unsafe fn new(gl: &glow::Context) -> Option<Self> {
        let version = egui_glow::ShaderVersion::get(gl);
        if !version.is_new_shader_interface() {
            log::info!("frosted header unavailable: {version:?} shaders");
            return None;
        }
        let header = version.version_declaration();
        unsafe {
            let blur = program(gl, header, BLUR)?;
            let compose = program(gl, header, COMPOSE)?;
            let liquid = program(gl, header, LIQUID)?;
            let vao = gl.create_vertex_array().ok()?;
            let location = |program, name: &str| gl.get_uniform_location(program, name);
            Some(Self {
                blur,
                compose,
                liquid,
                vao,
                header: Layers::new(gl)?,
                panes: Vec::new(),
                blur_texture: location(blur, "u_texture"),
                blur_step: location(blur, "u_step"),
                compose_sharp: location(compose, "u_sharp"),
                compose_clear: location(compose, "u_clear"),
                compose_deep: location(compose, "u_deep"),
                compose_fade: location(compose, "u_fade"),
                compose_saturation: location(compose, "u_saturation"),
                liquid_sharp: location(liquid, "u_sharp"),
                liquid_clear: location(liquid, "u_clear"),
                liquid_deep: location(liquid, "u_deep"),
                liquid_size: location(liquid, "u_size"),
                liquid_rect: location(liquid, "u_rect"),
                liquid_radius: location(liquid, "u_radius"),
                liquid_scale: location(liquid, "u_scale"),
                liquid_shadow: location(liquid, "u_shadow"),
                liquid_tint: location(liquid, "u_tint"),
            })
        }
    }

    /// Draws `pane` over the bound framebuffer.
    unsafe fn lens(&mut self, gl: &glow::Context, info: &egui::PaintCallbackInfo, pane: &Pane) {
        let scale = info.pixels_per_point;
        let [screen_w, screen_h] = info.screen_size_px.map(|side| side as i32);
        // The pane in pixels, y up, and the region around it, kept on screen.
        let left = pane.rect.left() * scale;
        let right = pane.rect.right() * scale;
        let bottom = screen_h as f32 - pane.rect.bottom() * scale;
        let top = screen_h as f32 - pane.rect.top() * scale;
        let pad = PAD * scale;
        let x = ((left - pad).floor() as i32).max(0);
        let y = ((bottom - pad).floor() as i32).max(0);
        let w = ((right + pad).ceil() as i32).min(screen_w) - x;
        let h = ((top + pad).ceil() as i32).min(screen_h) - y;
        let clip = info.clip_rect_in_pixels();
        if w <= 0 || h <= 0 || clip.width_px <= 0 || clip.height_px <= 0 {
            return;
        }
        unsafe {
            // Asked first: sizing a new target binds its own framebuffer.
            let screen = gl.get_parameter_framebuffer(glow::DRAW_FRAMEBUFFER_BINDING);
            let found = self.panes.iter().position(|(size, _)| *size == (w, h));
            let index = match found {
                Some(index) => index,
                None => {
                    if self.panes.len() >= PANES {
                        self.panes.remove(0).1.delete(gl);
                    }
                    let Some(layers) = Layers::new(gl) else {
                        return;
                    };
                    self.panes.push(((w, h), layers));
                    self.panes.len() - 1
                }
            };
            let blur_texture = self.blur_texture.clone();
            let blur_step = self.blur_step.clone();
            let liquid_locations = [
                self.liquid_sharp.clone(),
                self.liquid_clear.clone(),
                self.liquid_deep.clone(),
            ];
            let liquid_size = self.liquid_size.clone();
            let liquid_rect = self.liquid_rect.clone();
            let liquid_radius = self.liquid_radius.clone();
            let liquid_scale = self.liquid_scale.clone();
            let liquid_shadow = self.liquid_shadow.clone();
            let liquid_tint = self.liquid_tint.clone();
            let layers = &mut self.panes[index].1;
            layers.capture(
                gl,
                self.blur,
                self.vao,
                screen,
                (x, y, w, h),
                scale,
                &blur_texture,
                &blur_step,
            );
            gl.bind_framebuffer(glow::FRAMEBUFFER, screen);
            gl.viewport(x, y, w, h);
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(
                clip.left_px,
                clip.from_bottom_px,
                clip.width_px,
                clip.height_px,
            );
            gl.use_program(Some(self.liquid));
            layers.bind(gl, &liquid_locations);
            gl.uniform_2_f32(liquid_size.as_ref(), w as f32, h as f32);
            let half = ((right - left) / 2.0, (top - bottom) / 2.0);
            gl.uniform_4_f32(
                liquid_rect.as_ref(),
                left + half.0 - x as f32,
                bottom + half.1 - y as f32,
                half.0,
                half.1,
            );
            gl.uniform_1_f32(
                liquid_radius.as_ref(),
                (pane.radius * scale).min(half.0.min(half.1)),
            );
            gl.uniform_1_f32(liquid_scale.as_ref(), scale);
            gl.uniform_1_f32(liquid_shadow.as_ref(), pane.shadow);
            let [r, g, b, a] = pane.tint.to_array().map(|part| f32::from(part) / 255.0);
            gl.uniform_4_f32(liquid_tint.as_ref(), r, g, b, a);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            Layers::unbind(gl);
        }
    }

    /// Blurs the region of the bound framebuffer under `info`'s rectangle.
    unsafe fn frost(&mut self, gl: &glow::Context, info: &egui::PaintCallbackInfo, fade: i32) {
        let region = info.viewport_in_pixels();
        let clip = info.clip_rect_in_pixels();
        let (x, y, w, h) = (
            region.left_px,
            region.from_bottom_px,
            region.width_px,
            region.height_px,
        );
        if w <= 0 || h <= 0 {
            return;
        }
        unsafe {
            let screen = gl.get_parameter_framebuffer(glow::DRAW_FRAMEBUFFER_BINDING);
            let blur_texture = self.blur_texture.clone();
            let blur_step = self.blur_step.clone();
            let compose_locations = [
                self.compose_sharp.clone(),
                self.compose_clear.clone(),
                self.compose_deep.clone(),
            ];
            let compose_fade = self.compose_fade.clone();
            let compose_saturation = self.compose_saturation.clone();
            self.header.capture(
                gl,
                self.blur,
                self.vao,
                screen,
                (x, y, w, h),
                info.pixels_per_point,
                &blur_texture,
                &blur_step,
            );
            // Back onto the screen, within the clip.
            gl.bind_framebuffer(glow::FRAMEBUFFER, screen);
            gl.viewport(x, y, w, h);
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(
                clip.left_px,
                clip.from_bottom_px,
                clip.width_px,
                clip.height_px,
            );
            gl.use_program(Some(self.compose));
            self.header.bind(gl, &compose_locations);
            gl.uniform_1_f32(compose_fade.as_ref(), fade as f32 / h as f32);
            gl.uniform_1_f32(compose_saturation.as_ref(), SATURATION);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            Layers::unbind(gl);
            // egui restores the rest of its state after a callback.
        }
    }
}

impl Layers {
    unsafe fn new(gl: &glow::Context) -> Option<Self> {
        unsafe {
            Some(Self {
                sharp: Target::new(gl)?,
                clear: [Target::new(gl)?, Target::new(gl)?],
                deep: [Target::new(gl)?, Target::new(gl)?],
            })
        }
    }

    unsafe fn delete(self, gl: &glow::Context) {
        let [clear, clear_pass] = self.clear;
        let [deep, deep_pass] = self.deep;
        for target in [self.sharp, clear, clear_pass, deep, deep_pass] {
            unsafe { target.delete(gl) };
        }
    }

    /// Copies `region` (left, bottom, width and height in pixels) of `screen`
    /// and blurs it. Leaves the scissor test and blending off.
    unsafe fn capture(
        &mut self,
        gl: &glow::Context,
        blur: glow::Program,
        vao: glow::VertexArray,
        screen: Option<glow::Framebuffer>,
        (x, y, w, h): (i32, i32, i32, i32),
        scale: f32,
        blur_texture: &Option<glow::UniformLocation>,
        blur_step: &Option<glow::UniformLocation>,
    ) {
        let smaller = |(w, h): (i32, i32)| ((w / DOWNSCALE).max(1), (h / DOWNSCALE).max(1));
        let half = smaller((w, h));
        unsafe {
            self.sharp.resize(gl, (w, h));
            for target in &mut self.clear {
                target.resize(gl, half);
            }
            for target in &mut self.deep {
                target.resize(gl, smaller(half));
            }
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            blit(gl, screen, (x, y, x + w, y + h), &self.sharp);
            self.clear[0].copy(gl, &self.sharp);
            gl.bind_vertex_array(Some(vao));
            soften(gl, blur, &self.clear, 1, blur_texture, blur_step);
            self.deep[0].copy(gl, &self.clear[0]);
            soften(
                gl,
                blur,
                &self.deep,
                deep_passes(scale),
                blur_texture,
                blur_step,
            );
        }
    }

    /// Hands the program in use, through `locations`, the three copies.
    unsafe fn bind(&self, gl: &glow::Context, locations: &[Option<glow::UniformLocation>; 3]) {
        let layers = [&self.sharp, &self.clear[0], &self.deep[0]];
        for (unit, (location, target)) in (0..).zip(locations.iter().zip(layers)) {
            unsafe {
                gl.active_texture(glow::TEXTURE0 + unit);
                gl.bind_texture(glow::TEXTURE_2D, Some(target.texture));
                gl.uniform_1_i32(location.as_ref(), unit as i32);
            }
        }
    }

    /// Lets go of what [`Layers::bind`] bound, ending on the first unit.
    unsafe fn unbind(gl: &glow::Context) {
        for unit in (0..3).rev() {
            unsafe {
                gl.active_texture(glow::TEXTURE0 + unit);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
        }
    }
}

/// Copies `from`, two corners in pixels of `source`, over all of `target`.
unsafe fn blit(
    gl: &glow::Context,
    source: Option<glow::Framebuffer>,
    from: (i32, i32, i32, i32),
    target: &Target,
) {
    let (width, height) = target.size;
    let same = (from.2 - from.0, from.3 - from.1) == target.size;
    unsafe {
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, source);
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(target.framebuffer));
        gl.blit_framebuffer(
            from.0,
            from.1,
            from.2,
            from.3,
            0,
            0,
            width,
            height,
            glow::COLOR_BUFFER_BIT,
            if same { glow::NEAREST } else { glow::LINEAR },
        );
    }
}

/// Blurs the first of `targets` in place through the second, `passes` times
/// each way.
unsafe fn soften(
    gl: &glow::Context,
    blur: glow::Program,
    targets: &[Target; 2],
    passes: u32,
    texture_location: &Option<glow::UniformLocation>,
    step: &Option<glow::UniformLocation>,
) {
    let [one, two] = targets;
    let (width, height) = one.size;
    unsafe {
        gl.use_program(Some(blur));
        gl.active_texture(glow::TEXTURE0);
        gl.uniform_1_i32(texture_location.as_ref(), 0);
        gl.viewport(0, 0, width, height);
        for _ in 0..passes {
            for (from, to, across) in [(one, two, true), (two, one, false)] {
                gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(to.framebuffer));
                gl.bind_texture(glow::TEXTURE_2D, Some(from.texture));
                let (x, y) = if across {
                    (1.0 / width as f32, 0.0)
                } else {
                    (0.0, 1.0 / height as f32)
                };
                gl.uniform_2_f32(step.as_ref(), x, y);
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
            }
        }
    }
}

impl Target {
    unsafe fn new(gl: &glow::Context) -> Option<Self> {
        unsafe {
            let texture = gl.create_texture().ok()?;
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            for (parameter, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, parameter, value as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            let framebuffer = gl.create_framebuffer().ok()?;
            Some(Self {
                texture,
                framebuffer,
                size: (0, 0),
            })
        }
    }

    /// Fills this with all of `from`, scaled.
    unsafe fn copy(&self, gl: &glow::Context, from: &Target) {
        let (width, height) = from.size;
        unsafe { blit(gl, Some(from.framebuffer), (0, 0, width, height), self) };
    }

    /// Frees the texture and its framebuffer.
    unsafe fn delete(self, gl: &glow::Context) {
        unsafe {
            gl.delete_framebuffer(self.framebuffer);
            gl.delete_texture(self.texture);
        }
    }

    /// Gives the texture `size` pixels, when it has another size.
    unsafe fn resize(&mut self, gl: &glow::Context, size: (i32, i32)) {
        if self.size == size {
            return;
        }
        self.size = size;
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                size.0,
                size.1,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.framebuffer));
            gl.framebuffer_texture_2d(
                glow::DRAW_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(self.texture),
                0,
            );
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }
}

/// Compiles and links the shared vertex shader with `fragment`.
unsafe fn program(gl: &glow::Context, header: &str, fragment: &str) -> Option<glow::Program> {
    unsafe {
        let program = gl.create_program().ok()?;
        let mut shaders = Vec::new();
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, fragment),
        ] {
            let shader = gl.create_shader(kind).ok()?;
            gl.shader_source(shader, &format!("{header}{source}"));
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                log::warn!("frosted header shader: {}", gl.get_shader_info_log(shader));
                return None;
            }
            gl.attach_shader(program, shader);
            shaders.push(shader);
        }
        gl.link_program(program);
        for shader in shaders {
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
        }
        if !gl.get_program_link_status(program) {
            log::warn!(
                "frosted header program: {}",
                gl.get_program_info_log(program)
            );
            return None;
        }
        Some(program)
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;

    #[test]
    fn the_blur_deepens_with_the_scale_within_bounds() {
        assert_eq!(deep_passes(1.0), 2);
        assert!(deep_passes(1.5) > deep_passes(1.0));
        assert_eq!(deep_passes(0.1), 1);
        assert_eq!(deep_passes(9.0), MOST_DEEP_PASSES);
    }

    #[test]
    fn objects_stay_with_the_context_they_were_made_for() {
        let first = Arc::new(1);
        assert!(is_stale(None, &first));
        assert!(!is_stale(Some(&first), &first));
        assert!(!is_stale(Some(&first), &Arc::clone(&first)));
        // A new context, equal or not, is another one.
        assert!(is_stale(Some(&first), &Arc::new(1)));
    }
}
