// AI学WebGPU⑪ 给山谷加平行光、点光源和聚光灯 —— WebGPU 部分
// demo 页（11-valley-light.html）和短片都 import 这一份。
//
// 地形和第 9、10 篇是同一份 DEM、同一套网格；这里只换了片段着色器里的光照：
//   颜色 = 地表颜色 × (环境光 + 平行光 + Σ 点光源 / 聚光灯)
// 平行光（太阳 / 月亮）放在 uniform 里；点光源和聚光灯每盏 48 字节，放进一块 storage buffer，片段着色器循环累加。
export const G = 512, EXTENT = 23.7;
export const LIGHT_BYTES = 48;         // 一盏灯 48 字节：位置+范围、颜色+外锥角余弦、朝向+内锥角余弦，三行各 16 字节
export const MAX_LIGHTS = 1100;

export async function createValleyLight({ device, format, dem, osm }) {
  const dm = new Uint16Array(dem);
  const heights = new Float32Array(G * G);
  let hmin = Infinity, hmax = -Infinity;
  for (let i = 0; i < dm.length; i++) { const h = dm[i] / 10; heights[i] = h; if (h < hmin) hmin = h; if (h > hmax) hmax = h; }

  const S = GPUBufferUsage;
  const buf = (size, usage) => device.createBuffer({ size, usage });
  const heightBuf = buf(heights.byteLength, S.STORAGE | S.COPY_DST);
  device.queue.writeBuffer(heightBuf, 0, heights);
  const idx = new Uint32Array((G - 1) * (G - 1) * 6);
  for (let j = 0, k = 0; j < G - 1; j++) for (let i = 0; i < G - 1; i++) {
    const a = j * G + i, b = a + 1, c = a + G, d = c + 1;
    idx.set([a, c, b, b, c, d], k); k += 6;
  }
  const idxBuf = buf(idx.byteLength, S.INDEX | S.COPY_DST);
  device.queue.writeBuffer(idxBuf, 0, idx);

  // 光源数组：按「未对齐」写法最多要 64 字节一盏，按大的开
  const lightBuf = buf(MAX_LIGHTS * 64, S.STORAGE | S.COPY_DST);
  const lightData = new Float32Array(MAX_LIGHTS * 16);
  const markerBuf = buf(MAX_LIGHTS * 32, S.STORAGE | S.COPY_DST);
  const markerData = new Float32Array(MAX_LIGHTS * 8);

  const UNI_BYTES = 192;
  const uni = new ArrayBuffer(UNI_BYTES), uf = new Float32Array(uni), uu = new Uint32Array(uni);
  const uniBuf = buf(UNI_BYTES, S.UNIFORM | S.COPY_DST);

  // 两种光源结构体写法。aligned 是 demo 用的；naive 是对照实验：字段按「位置、颜色、朝向、三个数」的自然顺序声明，
  // JS 那边却按 12 个 float 紧挨着写，WGSL 里 vec3f 要按 16 字节对齐，两边对不上
  const LIGHT_STRUCT = {
    aligned: /* wgsl */`
struct Light {
  pos : vec3f,   range : f32,      // 位置（km），照多远（km）
  color : vec3f, cosOuter : f32,   // 颜色 × 亮度，外锥角的余弦（点光源填 -2，四面八方都照）
  dir : vec3f,   cosInner : f32,   // 聚光灯朝向，内锥角的余弦
};`,
    naive: /* wgsl */`
struct Light {
  pos : vec3f, color : vec3f, dir : vec3f,
  range : f32, cosOuter : f32, cosInner : f32,
};`,
  };

  const common = layout => /* wgsl */`
struct U {
  viewProj : mat4x4f,
  camPos : vec3f, exag : f32,
  sunDir : vec3f, hmin : f32,       // 平行光：指向光源的方向
  sunCol : vec3f, ambient : f32,
  ambCol : vec3f, nLights : u32,
  fogCol : vec3f, fogK : f32,
  material : u32, atten : u32, tonemap : u32, _e : u32,
  extent : f32, markerPx : f32, _a : f32, _b : f32,
  viewport : vec2f, _c : f32, _d : f32,
};
${LIGHT_STRUCT[layout]}
const G = ${G};
const D0 = 0.25;
@group(0) @binding(0) var<uniform> u : U;
@group(0) @binding(1) var<storage, read> heights : array<f32>;
@group(0) @binding(2) var<storage, read> lights : array<Light>;

fn cid(i : i32, j : i32) -> u32 { return u32(clamp(j, 0, G - 1) * G + clamp(i, 0, G - 1)); }
fn toKm(m : f32) -> f32 { return (m - u.hmin) * 0.001 * u.exag; }
fn cellH(i : i32, j : i32) -> f32 { return toKm(heights[cid(i, j)]); }

// 平行光：只有方向。照到每一点的方向都一样，也不随距离变暗
fn directional(n : vec3f) -> vec3f {
  return u.sunCol * max(dot(n, u.sunDir), 0.0);
}

// 点光源 / 聚光灯：方向是「这一点 → 灯」，每个像素都不一样；越远越暗
fn punctual(l : Light, world : vec3f, n : vec3f) -> vec3f {
  var L = l.pos - world;
  let d = length(L);
  L = L / d;
  // 三种衰减都按「离灯 0.25 km 处亮度 = 1」对齐，比的只是随距离变化的形状
  var a = 1.0;                                          // atten 0：不衰减
  if (u.atten != 0u && d > l.range) { return vec3f(0.0); }
  if (u.atten == 1u) { a = (1.0 - d / l.range) / (1.0 - D0 / l.range); }   // 1：线性
  if (u.atten == 2u) {                                  // 2：平方反比，乘上 glTF KHR_lights_punctual 推荐的范围窗口
    let w = clamp(1.0 - pow(d / l.range, 4.0), 0.0, 1.0);
    a = w * (D0 * D0) / max(d * d, 0.0025);
  }
  // 聚光灯：看这一点偏离灯轴多少（夹角余弦），内锥里全亮，外锥外全暗，中间按 glTF 参考写法过渡（线性插值再平方）
  // 点光源的 cosOuter = -2、cosInner = -1，这一项恒为 1
  let t = clamp((dot(-L, l.dir) - l.cosOuter) / max(0.001, l.cosInner - l.cosOuter), 0.0, 1.0);
  let spot = t * t;
  return l.color * a * spot * max(dot(n, L), 0.0);
}

fn lighting(world : vec3f, n : vec3f) -> vec3f {
  var sum = u.ambCol * u.ambient + directional(n);
  for (var k = 0u; k < u.nLights; k++) { sum += punctual(lights[k], world, n); }
  return sum;
}
`;

  const terrainCode = layout => common(layout) + /* wgsl */`
struct VOut { @builtin(position) pos : vec4f, @location(0) world : vec3f, @location(1) n : vec3f, @location(2) hm : f32 };
@vertex fn vs(@builtin(vertex_index) vi : u32) -> VOut {
  let i = i32(vi % u32(G)); let j = i32(vi / u32(G));
  let e = u.extent / f32(G - 1);
  let world = vec3f((f32(i) / f32(G - 1) - 0.5) * u.extent, cellH(i, j), (f32(j) / f32(G - 1) - 0.5) * u.extent);
  var o : VOut;
  o.pos = u.viewProj * vec4f(world, 1.0);
  o.world = world;
  o.n = normalize(vec3f(cellH(i - 1, j) - cellH(i + 1, j), 2.0 * e, cellH(i, j - 1) - cellH(i, j + 1)));
  o.hm = heights[cid(i, j)];
  return o;
}
fn albedo(hm : f32, n : vec3f) -> vec3f {
  if (u.material == 1u) { return vec3f(0.78); }            // 白模
  var c = mix(vec3f(0.19, 0.30, 0.17), vec3f(0.27, 0.38, 0.20), smoothstep(1600.0, 2600.0, hm));
  c = mix(c, vec3f(0.42, 0.38, 0.32), smoothstep(3000.0, 4000.0, hm));
  c = mix(c, vec3f(0.55, 0.53, 0.50), smoothstep(3900.0, 4500.0, hm));
  let steep = 1.0 - n.y;
  c = mix(c, vec3f(0.40, 0.37, 0.33), smoothstep(0.35, 0.6, steep) * 0.6);
  c = mix(c, vec3f(0.90, 0.93, 0.97), smoothstep(4700.0, 5000.0, hm) * (1.0 - smoothstep(0.45, 0.7, steep)));
  return c;
}
fn compress(x : f32) -> f32 {                              // 0.8 以下原样，以上慢慢逼近 1，几盏灯叠在一起不会一片死白
  if (x < 0.8) { return x; }
  return 0.8 + 0.2 * (1.0 - exp(-(x - 0.8) / 0.2));
}
@fragment fn fs(in : VOut) -> @location(0) vec4f {
  let n = normalize(in.n);
  if (u.material == 2u) { return vec4f(n * 0.5 + 0.5, 1.0); }   // 法线色图：x→红、y（朝上）→绿、z（朝南）→蓝
  var col = albedo(in.hm, n) * lighting(in.world, n);
  if (u.tonemap == 1u) { col = vec3f(compress(col.r), compress(col.g), compress(col.b)); }
  let f = 1.0 - exp(-distance(u.camPos, in.world) * u.fogK);
  col = mix(col, u.fogCol, f * 0.7);
  return vec4f(col, 1.0);
}
`;

  // 光源位置的小亮点（不参与光照，只是让人看见灯在哪）
  const markerCode = /* wgsl */`
struct U { viewProj : mat4x4f, a : vec4f, b : vec4f, c : vec4f, d : vec4f, e : vec4f, f : vec4u, g : vec4f, viewport : vec2f };
struct M { pos : vec3f, size : f32, col : vec4f };
@group(0) @binding(0) var<uniform> u : U;
@group(0) @binding(3) var<storage, read> marks : array<M>;
struct VOut { @builtin(position) pos : vec4f, @location(0) uv : vec2f, @location(1) col : vec4f };
@vertex fn vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VOut {
  let m = marks[ii];
  let corner = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1))[vi];
  var c = u.viewProj * vec4f(m.pos, 1.0);
  c = vec4f(c.xy + corner * m.size / u.viewport * c.w, c.z, c.w);
  var o : VOut; o.pos = c; o.uv = corner; o.col = m.col; return o;
}
@fragment fn fs(in : VOut) -> @location(0) vec4f {
  let r = length(in.uv); if (r > 1.0) { discard; }
  let core = smoothstep(0.45, 0.15, r);
  let glow = (1.0 - r) * (1.0 - r);
  return vec4f(mix(in.col.rgb, vec3f(1.0), core) * (glow + core), 1.0) * in.col.a;
}
`;

  const DS = write => ({ format: "depth24plus", depthWriteEnabled: write, depthCompare: "less" });
  const terrainPipes = {}, terrainBGs = {};
  for (const layout of ["aligned", "naive"]) {
    const module = device.createShaderModule({ code: terrainCode(layout) });
    const p = device.createRenderPipeline({ layout: "auto", vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" }, depthStencil: DS(true) });
    terrainPipes[layout] = p;
    terrainBGs[layout] = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: { buffer: heightBuf } }, { binding: 2, resource: { buffer: lightBuf } }] });
  }
  const mMod = device.createShaderModule({ code: markerCode });
  const markerPipe = device.createRenderPipeline({ layout: "auto", vertex: { module: mMod, entryPoint: "vs" },
    fragment: { module: mMod, entryPoint: "fs", targets: [{ format, blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "zero", dstFactor: "one" } } }] },
    primitive: { topology: "triangle-list" }, depthStencil: DS(false) });
  const markerBG = device.createBindGroup({ layout: markerPipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: uniBuf } }, { binding: 3, resource: { buffer: markerBuf } }] });

  // ---------- 场景里的灯 ----------
  const groundKm = (x, z) => {                                 // 某点地面高度（画面 km），双线性
    const gi = Math.min(G - 1.001, Math.max(0, (x / EXTENT + 0.5) * (G - 1)));
    const gj = Math.min(G - 1.001, Math.max(0, (z / EXTENT + 0.5) * (G - 1)));
    const i = Math.floor(gi), j = Math.floor(gj), fx = gi - i, fz = gj - j;
    const h = (a, b) => heights[b * G + a];
    const m = (h(i, j) * (1 - fx) + h(i + 1, j) * fx) * (1 - fz) + (h(i, j + 1) * (1 - fx) + h(i + 1, j + 1) * fx) * fz;
    return (m - hmin) * 0.001 * opt.exag;
  };
  const river = osm.river;                                     // 金沙江，[x, z] km，上游在前，约 0.1 km 一个点
  const riverLen = (river.length - 1) * 0.1;
  const along = s => {                                         // 沿河走 s km 处的位置和走向
    const t = Math.min(river.length - 1.001, Math.max(0, s / 0.1));
    const i = Math.floor(t), f = t - i, a = river[i], b = river[i + 1];
    const x = a[0] + (b[0] - a[0]) * f, z = a[1] + (b[1] - a[1]) * f;
    const k = Math.min(river.length - 1, i + 8), q = Math.max(0, i - 8);
    const dx = river[k][0] - river[q][0], dz = river[k][1] - river[q][1], l = Math.hypot(dx, dz) || 1;
    return { x, z, fx: dx / l, fz: dz / l };
  };
  let extra = [];                                              // 性能实验：额外随机加的灯
  const rng = (() => { let s = 7; return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; })();

  const opt = {
    exag: 1.5,
    material: "color",         // color 海拔设色 / white 白模 / normal 法线色图
    sun: { on: true, az: 315, alt: 45, color: [1, 0.97, 0.92], intensity: 0.8 },   // 方位角从正北顺时针，高度角从地平线起
    ambient: 0.32, ambCol: [1, 1, 1],
    atten: 2,                  // 0 不衰减 / 1 线性 / 2 平方反比
    tonemap: true, layout: "aligned",
    villages: { on: false, range: 1.6, intensity: 3.5, height: 0.05, color: [1.0, 0.62, 0.28] },
    ball: { on: false, s: 12.0, height: 0.25, range: 3.0, intensity: 12, color: [1.0, 0.85, 0.6] },
    heli: { on: false, s: 8, way: 1, from: 7, to: 18.5, speed: 0.35, height: 1.4, range: 6.0, intensity: 160, inner: 12, outer: 22, pitch: 55, sweep: 18, color: [1.0, 0.97, 0.9], aim: null },   // 在虎跳峡那一段（沿河 7~18.5 km）来回飞
    extraLights: 0,
    markers: true,
    cam: { yaw: -0.8, pitch: 0.4, dist: 25, tx: 0, ty: 1.2, tz: 0 },
    clear: [0.33, 0.38, 0.45], fog: [0.33, 0.38, 0.45], fogK: 0.018,
    camera: null,               // 短片用：直接给 { M, eye }
  };

  const sunDir = () => {                                       // 方位角、高度角 → 指向光源的单位向量（x 东、y 上、z 南）
    const az = opt.sun.az * Math.PI / 180, alt = opt.sun.alt * Math.PI / 180;
    return [Math.sin(az) * Math.cos(alt), Math.sin(alt), -Math.cos(az) * Math.cos(alt)];
  };

  // 当前开着的点光源和聚光灯，按 48 字节一盏的格式摆好
  function collectLights(time) {
    const L = [];
    const add = (pos, range, color, k, dir = [0, -1, 0], inner = -1, outer = -2) => L.push({ pos, range, color: color.map(c => c * k), dir, inner, outer });
    const { ball, heli, villages } = opt;
    if (heli.on) {
      let p, d;
      const a = along(heli.s);
      p = [a.x, groundKm(a.x, a.z) + heli.height, a.z];
      if (heli.aim) {
        d = [heli.aim[0] - p[0], heli.aim[1] - p[1], heli.aim[2] - p[2]];
      } else {                                                 // 朝前下方，左右来回扫
        const yaw = Math.sin(time * 0.9) * heli.sweep * Math.PI / 180, pt = heli.pitch * Math.PI / 180;
        const hx = a.fx * heli.way, hz = a.fz * heli.way;    // 往回飞时机头调头
        const fx = hx * Math.cos(yaw) - hz * Math.sin(yaw), fz = hx * Math.sin(yaw) + hz * Math.cos(yaw);
        d = [fx * Math.cos(pt), -Math.sin(pt), fz * Math.cos(pt)];
      }
      const l = Math.hypot(...d); d = d.map(v => v / l);
      add(p, heli.range, heli.color, heli.intensity, d, Math.cos(heli.inner * Math.PI / 180), Math.cos(heli.outer * Math.PI / 180));
      L[L.length - 1].kind = "heli";
    }
    if (ball.on) {
      const a = along(ball.s);
      add([a.x, groundKm(a.x, a.z) + ball.height, a.z], ball.range, ball.color, ball.intensity);
      L[L.length - 1].kind = "ball";
    }
    if (villages.on) for (const [x, z] of osm.lights) add([x, groundKm(x, z) + villages.height, z], villages.range, villages.color, villages.intensity);
    if (opt.extraLights !== extra.length) {
      extra = [];
      for (let i = 0; i < opt.extraLights; i++) { const x = (rng() - 0.5) * EXTENT * 0.96, z = (rng() - 0.5) * EXTENT * 0.96; extra.push([x, z]); }
    }
    for (const [x, z] of extra) add([x, groundKm(x, z) + villages.height, z], villages.range, villages.color, villages.intensity);
    return L.slice(0, MAX_LIGHTS);
  }

  function packLights(L) {
    const f = lightData;
    if (opt.layout === "aligned") {                            // 每盏 12 个 float：pos range | color cosOuter | dir cosInner
      L.forEach((l, i) => f.set([...l.pos, l.range, ...l.color, l.outer, ...l.dir, l.inner], i * 12));
      return L.length * 48;
    }
    // 对照：按自然顺序紧挨着写 pos color dir range cosOuter cosInner，也是 12 个 float、48 字节
    L.forEach((l, i) => f.set([...l.pos, ...l.color, ...l.dir, l.range, l.outer, l.inner], i * 12));
    return L.length * 48;
  }

  let lastLights = [];
  function writeFrame(time, w, h) {
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const { M, eye } = opt.camera || viewProj(w / h);
    const L = collectLights(time); lastLights = L;
    const bytes = packLights(L);
    if (bytes) device.queue.writeBuffer(lightBuf, 0, lightData, 0, bytes / 4);
    let nm = 0;
    if (opt.markers) for (const l of L) {
      const big = l.kind === "heli" || l.kind === "ball";
      const c = l.color, m = Math.max(...c) || 1;
      markerData.set([...l.pos, big ? 9 : 4, c[0] / m, c[1] / m, c[2] / m, big ? 1 : 0.7], nm * 8); nm++;
    }
    if (nm) device.queue.writeBuffer(markerBuf, 0, markerData, 0, nm * 8);
    uf.set(M, 0); uf.set(eye, 16); uf[19] = opt.exag;
    uf.set(sunDir(), 20); uf[23] = hmin;
    uf.set(opt.sun.on ? opt.sun.color.map(c => c * opt.sun.intensity) : [0, 0, 0], 24); uf[27] = opt.ambient;
    uf.set(opt.ambCol, 28); uu[31] = L.length;
    uf.set(opt.fog, 32); uf[35] = opt.fogK;
    uu[36] = { color: 0, white: 1, normal: 2 }[opt.material]; uu[37] = opt.atten; uu[38] = opt.tonemap ? 1 : 0;
    uf[40] = EXTENT; uf[41] = 0; uf[44] = w; uf[45] = h;
    device.queue.writeBuffer(uniBuf, 0, uni);
    return nm;
  }

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = a => { const l = Math.hypot(...a); return a.map(x => x / l); };
  const FOV_F = 1 / Math.tan(Math.PI / 8);
  function basis(aspect) {
    const c = opt.cam, target = [c.tx, c.ty, c.tz];
    const dist = c.dist * Math.max(1, 1.1 / aspect);
    const eye = [target[0] + dist * Math.cos(c.pitch) * Math.sin(c.yaw), target[1] + dist * Math.sin(c.pitch), target[2] + dist * Math.cos(c.pitch) * Math.cos(c.yaw)];
    const z = norm(sub(eye, target)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
    return { eye, x, y, z };
  }
  function viewProj(aspect) {
    const { eye, x, y, z } = basis(aspect);
    const V = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
    const f = FOV_F, near = 0.3, far = 300;
    const P = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0];
    const M = new Array(16).fill(0);
    for (let col = 0; col < 4; col++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) M[col * 4 + r] += P[k * 4 + r] * V[col * 4 + k];
    return { M, eye };
  }
  // 屏幕上一点（-1~1）沿视线往前走，碰到地面就停：「指哪照哪」用
  function pick(nx, ny, aspect) {
    if (opt.camera) return null;
    const { eye, x, y, z } = basis(aspect);
    const d = norm([0, 1, 2].map(k => x[k] * nx * aspect / FOV_F + y[k] * ny / FOV_F - z[k]));
    let p = eye.slice();
    for (let t = 0; t < 4000; t++) {
      p = [p[0] + d[0] * 0.02, p[1] + d[1] * 0.02, p[2] + d[2] * 0.02];
      if (Math.abs(p[0]) > EXTENT / 2 || Math.abs(p[2]) > EXTENT / 2) { if (p[1] < 0) return null; continue; }
      if (p[1] <= groundKm(p[0], p[2])) return p;
    }
    return null;
  }

  let depthTex = null;
  function draw(view, width, height, time = 0) {
    const nm = writeFrame(time, width, height);
    if (!depthTex || depthTex.width !== width || depthTex.height !== height) {
      depthTex?.destroy();
      depthTex = device.createTexture({ size: [width, height], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    const enc = device.createCommandEncoder();
    const [r, g, b] = opt.clear;
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view, clearValue: { r, g, b, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    pass.setPipeline(terrainPipes[opt.layout]); pass.setBindGroup(0, terrainBGs[opt.layout]);
    pass.setIndexBuffer(idxBuf, "uint32"); pass.drawIndexed(idx.length);
    if (nm) { pass.setPipeline(markerPipe); pass.setBindGroup(0, markerBG); pass.draw(6, nm); }
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  function advance(dt) {                                       // 直升机沿河来回飞
    const h = opt.heli;
    if (!h.on || h.aim) return;
    h.s += dt * h.speed * h.way;
    if (h.s > h.to) { h.s = h.to; h.way = -1; }
    if (h.s < h.from) { h.s = h.from; h.way = 1; }
  }

  // 探照灯光束的中心打在地面哪一点（镜头跟拍用）
  function spotTarget() {
    const l = lastLights.find(l => l.kind === "heli");
    if (!l) return null;
    let p = l.pos.slice();
    for (let t = 0; t < 2000; t++) {
      p = [p[0] + l.dir[0] * 0.01, p[1] + l.dir[1] * 0.01, p[2] + l.dir[2] * 0.01];
      if (p[1] <= groundKm(p[0], p[2])) return p;
    }
    return null;
  }

  return { opt, draw, pick, advance, spotTarget, along, groundKm, riverLen, viewProj, sunDir, hmin, hmax, get lights() { return lastLights; } };
}
