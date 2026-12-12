// AI学WebGPU⑩ 在 3D 山谷里蓄一座湖 —— 地形、雨、水的 WebGPU 部分
// demo 页（10-valley-lake.html）和短片（film/10-lake/film.js）都 import 这一份，画面是同一套代码算出来的。
//
// 每一步（step）做的事：
//   1. 上一步落地的雨滴折算成水深（整数原子计数 → 米）
//   2. 水流计算 substeps 步：每个格子看上下左右四个邻居，按「地面 + 水深」的高差算出流进流出多少
//      两块 buffer 交替：读 A 写 B、读 B 写 A；substeps 取偶数，走完水深回到 A
//   3. 雨滴下落，落到地面或水面就把水交给那个格子，自己回到天上
//   4. 画：地形 → 水面（半透明，只查深度不写深度）→ 雨
export const G = 512, EXTENT = 23.7;                       // 网格边长，地面边长（km）
export const CELL_M = EXTENT * 1000 / (G - 1);             // 一个格子约 46.4 m

export async function createLake({ device, format, dem, drops = 100_000, rainDepth, seed = 1 }) {
  // ---------- 地形：512×512 个高程，单位分米（和第 9 篇同一份） ----------
  const dm = new Uint16Array(dem);
  const heights = new Float32Array(G * G);
  let hmin = Infinity, hmax = -Infinity;
  for (let i = 0; i < dm.length; i++) { const h = dm[i] / 10; heights[i] = h; if (h < hmin) hmin = h; if (h > hmax) hmax = h; }

  const S = GPUBufferUsage;
  const buf = (size, usage) => device.createBuffer({ size, usage });
  const heightBuf = buf(heights.byteLength, S.STORAGE | S.COPY_DST);
  device.queue.writeBuffer(heightBuf, 0, heights);
  // 水深（米）：两块一样大的 buffer，乒乓交替读写
  const waterA = buf(G * G * 4, S.STORAGE | S.COPY_DST | S.COPY_SRC);
  const waterB = buf(G * G * 4, S.STORAGE | S.COPY_DST | S.COPY_SRC);
  // 落地的雨滴先用整数原子计数攒着（atomicAdd 只支持 i32/u32），下一步再折算成水深
  const rainAcc = buf(G * G * 4, S.STORAGE | S.COPY_DST);
  // 对照实验：从同一个状态出发，两块 buffer 和一块 buffer 各分一次水，记下结果不同的格子
  const waterC = buf(G * G * 4, S.STORAGE | S.COPY_DST);
  const diffBuf = buf(G * G * 4, S.STORAGE | S.COPY_DST | S.COPY_SRC);
  // 总水量、最大水深：每个工作组 256 格求和 + 求最大值，读回 8 KB
  const WG_SUM = G * G / 256;
  const partialBuf = buf(WG_SUM * 8, S.STORAGE | S.COPY_SRC);
  const readBuf = buf(WG_SUM * 8, S.MAP_READ | S.COPY_DST);

  const idx = new Uint32Array((G - 1) * (G - 1) * 6);
  for (let j = 0, k = 0; j < G - 1; j++) for (let i = 0; i < G - 1; i++) {
    const a = j * G + i, b = a + 1, c = a + G, d = c + 1;
    idx.set([a, c, b, b, c, d], k); k += 6;
  }
  const idxBuf = buf(idx.byteLength, S.INDEX | S.COPY_DST);
  device.queue.writeBuffer(idxBuf, 0, idx);

  // ---------- 雨滴：每颗 32 字节 ----------
  const DROP_BYTES = 32;
  const dropBuf = buf(drops * DROP_BYTES, S.STORAGE | S.COPY_DST);
  rainDepth ??= 0.6 * 100_000 / drops;                    // 每颗雨落地给格子加多少米水；雨滴少时每颗多带一点，总雨量不变

  const UNI_BYTES = 160;
  const uni = new ArrayBuffer(UNI_BYTES), uf = new Float32Array(uni), uu = new Uint32Array(uni);
  const uniBuf = buf(UNI_BYTES, S.UNIFORM | S.COPY_DST);

  const common = /* wgsl */`
struct U {
  viewProj : mat4x4f,
  camPos : vec3f, dt : f32,
  sun : vec3f, extent : f32,
  hmin : f32, exag : f32, heavy : f32, time : f32,
  viewport : vec2f, count : u32, frame : u32,
  rainDepth : f32, open : u32, raining : f32, diag : f32,
  fogCol : vec3f, fogK : f32,
};
struct Drop { pos : vec3f, life : f32, vel : vec3f, state : f32 };
const G = ${G};
@group(0) @binding(0) var<uniform> u : U;
@group(0) @binding(1) var<storage, read> heights : array<f32>;

fn cid(i : i32, j : i32) -> u32 { return u32(clamp(j, 0, G - 1) * G + clamp(i, 0, G - 1)); }
fn toKm(m : f32) -> f32 { return (m - u.hmin) * 0.001 * u.exag; }   // 米 → 画面高度（km × 夸张）
fn cellH(i : i32, j : i32) -> f32 { return toKm(heights[cid(i, j)]); }
`;

  // ---------- 水流计算：每个格子看上下左右四个邻居，按水面高差算流进流出 ----------
  // flow(i→n) 和 flow(n→i) 严格互为相反数；只要两边读到的是同一份旧水深，总水量就不变
  const simCode = (WX, WY) => common + /* wgsl */`
@group(0) @binding(3) var<storage, read_write> rainAcc : array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> src : array<f32>;
@group(0) @binding(5) var<storage, read_write> dst : array<f32>;
@group(0) @binding(6) var<storage, read_write> partial : array<vec2f>;
@group(0) @binding(7) var<storage, read> other : array<f32>;
@group(0) @binding(8) var<storage, read_write> diff : array<f32>;

const C = 0.2;                                     // 每步最多抹平高差的 20%
fn flow(hi : f32, di : f32, hn : f32, dn : f32) -> f32 {
  // 正数 = 从 i 流向 n；一步最多交出自己水深的 1/4，四个方向加起来不会变成负数
  return clamp(C * ((hi + di) - (hn + dn)), -0.25 * dn, 0.25 * di);
}
fn onEdge(x : i32, y : i32) -> bool { return x == 0 || y == 0 || x == G - 1 || y == G - 1; }
const OFF = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));

// 两块 buffer：读 src、写 dst
@compute @workgroup_size(${WX}, ${WY})
fn stepPingPong(@builtin(global_invocation_id) gid : vec3u) {
  let x = i32(gid.x); let y = i32(gid.y);
  if (x >= G || y >= G) { return; }
  let i = u32(y * G + x);
  let hi = heights[i]; let di = src[i];
  var out = 0.0;
  for (var k = 0; k < 4; k++) {
    let n = vec2i(x, y) + OFF[k];
    if (any(n < vec2i(0)) || any(n >= vec2i(G))) { continue; }   // 图外当墙
    let j = u32(n.y * G + n.x);
    out += flow(hi, di, heights[j], src[j]);
  }
  var d = max(di - out, 0.0);
  if (u.open == 1u && onEdge(x, y)) { d = 0.0; }                 // 开口：流到图边的水离开
  dst[i] = d;
}

// 一块 buffer：读邻居、写自己都在 dst 上，邻居可能已经被别的线程改过
@compute @workgroup_size(${WX}, ${WY})
fn stepInPlace(@builtin(global_invocation_id) gid : vec3u) {
  let x = i32(gid.x); let y = i32(gid.y);
  if (x >= G || y >= G) { return; }
  let i = u32(y * G + x);
  let hi = heights[i]; let di = dst[i];
  var out = 0.0;
  for (var k = 0; k < 4; k++) {
    let n = vec2i(x, y) + OFF[k];
    if (any(n < vec2i(0)) || any(n >= vec2i(G))) { continue; }
    let j = u32(n.y * G + n.x);
    out += flow(hi, di, heights[j], dst[j]);
  }
  var d = max(di - out, 0.0);
  if (u.open == 1u && onEdge(x, y)) { d = 0.0; }
  dst[i] = d;
}

// 两种结果逐格比：不同就记 1，之后每步淡掉一点
@compute @workgroup_size(256)
fn compare(@builtin(global_invocation_id) gid : vec3u) {
  let i = gid.x; if (i >= u32(G * G)) { return; }
  let e = abs(src[i] - other[i]);
  diff[i] = max(diff[i] * 0.985, select(0.0, 1.0, e > 0.0));
}

// 上一步落地的雨滴折算成水深
@compute @workgroup_size(256)
fn absorb(@builtin(global_invocation_id) gid : vec3u) {
  let i = gid.x; if (i >= u32(G * G)) { return; }
  let n = atomicExchange(&rainAcc[i], 0u);
  if (n > 0u) { dst[i] += f32(n) * u.rainDepth; }
}

// 总水量和最大水深：每组 256 格树形归约（第 8 篇的写法）
var<workgroup> sh : array<vec2f, 256>;
@compute @workgroup_size(256)
fn reduce(@builtin(global_invocation_id) gid : vec3u, @builtin(local_invocation_index) li : u32, @builtin(workgroup_id) wg : vec3u) {
  let d = src[gid.x];
  sh[li] = vec2f(d, d);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { let o = sh[li + s]; sh[li] = vec2f(sh[li].x + o.x, max(sh[li].y, o.y)); }
    workgroupBarrier();
  }
  if (li == 0u) { partial[wg.x] = sh[0]; }
}
`;

  const dropCode = common + /* wgsl */`
@group(0) @binding(2) var<storage, read_write> drops : array<Drop>;
@group(0) @binding(3) var<storage, read_write> rainAcc : array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> water : array<f32>;

var<private> rng : u32;
fn pcg(v : u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd() -> f32 { rng = pcg(rng); return f32(rng) / 4294967296.0; }
fn toGrid(p : vec2f) -> vec2f { return (p / u.extent + 0.5) * f32(G - 1); }
fn surf(i : i32, j : i32) -> f32 { let k = cid(i, j); return toKm(heights[k] + water[k]); }
fn surfAt(p : vec2f) -> f32 {                                  // 地面 + 水面，双线性插值
  let g = toGrid(p); let f = fract(g); let i = vec2i(floor(g));
  return mix(mix(surf(i.x, i.y), surf(i.x + 1, i.y), f.x), mix(surf(i.x, i.y + 1), surf(i.x + 1, i.y + 1), f.x), f.y);
}

@compute @workgroup_size(256)
fn step(@builtin(global_invocation_id) gid : vec3u) {
  let i = gid.x; if (i >= u.count) { return; }
  rng = pcg(i ^ pcg(u.frame));
  var d = drops[i];
  if (d.state < 0.5) {                                         // 等待
    if (u.raining > 0.5) { d.life -= u.dt * (1.0 + u.heavy * 20.0); }
    if (d.life <= 0.0) {
      let top = toKm(${hmax.toFixed(1)}) + 1.0;
      d.pos = vec3f((rnd() - 0.5) * u.extent, top + rnd() * 3.0, (rnd() - 0.5) * u.extent);
      d.vel = vec3f(0.35, -3.0 * (1.0 + u.heavy * 0.3), 0.15);
      d.state = 1.0;
    }
  } else {                                                     // 空中下落
    d.pos += d.vel * u.dt;
    if (any(abs(d.pos.xz) > vec2f(u.extent * 0.5))) { d.state = 0.0; d.life = rnd() * 3.0; }
    else if (d.pos.y <= surfAt(d.pos.xz)) {                      // 落到地面或水面：把水交给这个格子
      let g = vec2i(round(toGrid(d.pos.xz)));
      atomicAdd(&rainAcc[cid(g.x, g.y)], 1u);
      d.state = 0.0; d.life = rnd() * 3.0;
    }
  }
  drops[i] = d;
}
`;

  const shade = /* wgsl */`
fn fog(col : vec3f, world : vec3f) -> vec3f {
  let f = 1.0 - exp(-distance(u.camPos, world) * u.fogK);
  return mix(col, u.fogCol, f * 0.7);
}`;

  const terrainCode = common + shade + /* wgsl */`
@group(0) @binding(8) var<storage, read> diff : array<f32>;
struct VOut { @builtin(position) pos : vec4f, @location(0) world : vec3f, @location(1) n : vec3f, @location(2) hm : f32, @location(3) df : f32 };
@vertex fn vs(@builtin(vertex_index) vi : u32) -> VOut {
  let i = i32(vi % u32(G)); let j = i32(vi / u32(G));
  let e = u.extent / f32(G - 1);
  let world = vec3f((f32(i) / f32(G - 1) - 0.5) * u.extent, cellH(i, j), (f32(j) / f32(G - 1) - 0.5) * u.extent);
  var o : VOut;
  o.pos = u.viewProj * vec4f(world, 1.0);
  o.world = world;
  o.n = normalize(vec3f(cellH(i - 1, j) - cellH(i + 1, j), 2.0 * e, cellH(i, j - 1) - cellH(i, j + 1)));
  o.hm = heights[cid(i, j)];
  o.df = diff[cid(i, j)] * u.diag;
  return o;
}
@fragment fn fs(in : VOut) -> @location(0) vec4f {
  let n = normalize(in.n); let hm = in.hm;
  var c = mix(vec3f(0.19, 0.30, 0.17), vec3f(0.27, 0.38, 0.20), smoothstep(1600.0, 2600.0, hm));
  c = mix(c, vec3f(0.42, 0.38, 0.32), smoothstep(3000.0, 4000.0, hm));
  c = mix(c, vec3f(0.55, 0.53, 0.50), smoothstep(3900.0, 4500.0, hm));
  let steep = 1.0 - n.y;
  c = mix(c, vec3f(0.40, 0.37, 0.33), smoothstep(0.35, 0.6, steep) * 0.6);
  c = mix(c, vec3f(0.90, 0.93, 0.97), smoothstep(4700.0, 5000.0, hm) * (1.0 - smoothstep(0.45, 0.7, steep)));
  var col = c * (0.32 + 0.8 * max(dot(n, u.sun), 0.0));
  col = mix(col, vec3f(1.0, 0.25, 0.2), in.df);                // 对照实验：结果不同的格子标红
  return vec4f(fog(col, in.world), 1.0);
}
`;

  // 水面：和地形同一套网格，高度 = 地面 + 水深；没水的格子压到地面下面一点
  const waterCode = common + shade + /* wgsl */`
@group(0) @binding(4) var<storage, read> water : array<f32>;
struct VOut { @builtin(position) pos : vec4f, @location(0) world : vec3f, @location(1) n : vec3f, @location(2) d : f32 };
fn ws(i : i32, j : i32) -> f32 { let k = cid(i, j); return toKm(heights[k] + water[k]); }
@vertex fn vs(@builtin(vertex_index) vi : u32) -> VOut {
  let i = i32(vi % u32(G)); let j = i32(vi / u32(G));
  let k = cid(i, j); let d = water[k];
  let e = u.extent / f32(G - 1);
  var y = toKm(heights[k] + d);
  if (d < 0.05) { y = toKm(heights[k]) - 0.004; }
  let world = vec3f((f32(i) / f32(G - 1) - 0.5) * u.extent, y, (f32(j) / f32(G - 1) - 0.5) * u.extent);
  var o : VOut;
  o.pos = u.viewProj * vec4f(world, 1.0);
  o.world = world; o.d = d;
  o.n = normalize(vec3f(ws(i - 1, j) - ws(i + 1, j), 2.0 * e, ws(i, j - 1) - ws(i, j + 1)));
  return o;
}
@fragment fn fs(in : VOut) -> @location(0) vec4f {
  if (in.d < 0.03) { discard; }
  let n = normalize(in.n);
  let v = normalize(u.camPos - in.world);
  let deep = smoothstep(0.0, 120.0, in.d);
  var col = mix(vec3f(0.30, 0.66, 0.70), vec3f(0.04, 0.17, 0.33), deep);
  col *= 0.55 + 0.6 * max(dot(n, u.sun), 0.0);
  let fres = pow(1.0 - max(dot(n, v), 0.0), 4.0);
  let spec = pow(max(dot(reflect(-u.sun, n), v), 0.0), 90.0);
  col = col + vec3f(0.55, 0.62, 0.70) * fres * 0.5 + vec3f(1.0, 0.95, 0.85) * spec * 0.9;
  let a = clamp(mix(0.22, 0.72, deep) + fres * 0.25, 0.0, 1.0) * smoothstep(0.03, 0.6, in.d);
  return vec4f(fog(col, in.world), a);
}
`;

  const rainCode = common + /* wgsl */`
@group(0) @binding(2) var<storage, read> drops : array<Drop>;
struct VOut { @builtin(position) pos : vec4f, @location(0) col : vec4f };
@vertex fn vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VOut {
  var o : VOut;
  let d = drops[ii];
  if (d.state < 0.5) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let a = d.pos; let b = d.pos - d.vel * 0.06;
  o.col = vec4f(0.75, 0.84, 0.95, 0.22);
  let ca = u.viewProj * vec4f(a, 1.0); let cb = u.viewProj * vec4f(b, 1.0);
  let sa = ca.xy / ca.w * u.viewport; let sb = cb.xy / cb.w * u.viewport;
  var dir = sb - sa; if (length(dir) < 1e-4) { dir = vec2f(1.0, 0.0); }
  let side = normalize(vec2f(-dir.y, dir.x)) * 1.2 / u.viewport;
  let corner = array<vec2f, 6>(vec2f(0, -1), vec2f(0, 1), vec2f(1, -1), vec2f(1, -1), vec2f(0, 1), vec2f(1, 1))[vi];
  let c = select(ca, cb, corner.x > 0.5);
  o.pos = vec4f(c.xy + side * corner.y * c.w, c.z, c.w);
  return o;
}
@fragment fn fs(in : VOut) -> @location(0) vec4f { return in.col; }
`;

  // ---------- 管线 ----------
  const simMod = device.createShaderModule({ code: simCode(16, 16) });
  const dropMod = device.createShaderModule({ code: dropCode });
  const cpipe = (module, entryPoint) => device.createComputePipeline({ layout: "auto", compute: { module, entryPoint } });
  const absorbPipe = cpipe(simMod, "absorb"), reducePipe = cpipe(simMod, "reduce"), comparePipe = cpipe(simMod, "compare");
  const dropPipe = cpipe(dropMod, "step");

  const tMod = device.createShaderModule({ code: terrainCode });
  const wMod = device.createShaderModule({ code: waterCode });
  const rMod = device.createShaderModule({ code: rainCode });
  const DS = write => ({ format: "depth24plus", depthWriteEnabled: write, depthCompare: "less" });
  const blendAlpha = { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } };
  const blendAdd = { color: { srcFactor: "src-alpha", dstFactor: "one" }, alpha: { srcFactor: "zero", dstFactor: "one" } };
  const rpipe = (module, blend, write) => device.createRenderPipeline({
    layout: "auto", vertex: { module, entryPoint: "vs" },
    fragment: { module, entryPoint: "fs", targets: [blend ? { format, blend } : { format }] },
    primitive: { topology: "triangle-list" }, depthStencil: DS(write),
  });
  const terrainPipe = rpipe(tMod, null, true);
  const waterPipes = {
    normal: rpipe(wMod, blendAlpha, false),      // 混色，只查深度不写深度（先画地形再画它）
    waterfirst: rpipe(wMod, blendAlpha, true),   // 混色，写深度（先画它再画地形）
    opaque: rpipe(wMod, null, true),             // 不混色
  };
  const rainPipe = rpipe(rMod, blendAdd, false);

  const bg = (pipe, entries) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
    entries: Object.entries(entries).map(([b, buffer]) => ({ binding: +b, resource: { buffer } })) });
  // 水流计算那一步按工作组尺寸各建一套（layout: "auto" 生成的布局不能跨管线共用，bind group 也要各建各的）
  const steps = {};
  for (const [WX, WY] of [[16, 16], [8, 8]]) {
    const mod = WX === 16 ? simMod : device.createShaderModule({ code: simCode(WX, WY) });
    const pp = cpipe(mod, "stepPingPong"), ip = cpipe(mod, "stepInPlace");
    steps[WX + "x" + WY] = { WX, WY, pp, ip,
      AB: bg(pp, { 0: uniBuf, 1: heightBuf, 4: waterA, 5: waterB }),     // 读 A 写 B
      BA: bg(pp, { 0: uniBuf, 1: heightBuf, 4: waterB, 5: waterA }),     // 读 B 写 A
      IP: bg(ip, { 0: uniBuf, 1: heightBuf, 5: waterA }),                // 只有 A
      IPdiag: bg(ip, { 0: uniBuf, 1: heightBuf, 5: waterC }) };
  }
  const bgCompare = bg(comparePipe, { 4: waterB, 7: waterC, 8: diffBuf });
  const bgAbsorb = bg(absorbPipe, { 0: uniBuf, 3: rainAcc, 5: waterA });
  const bgReduce = bg(reducePipe, { 4: waterA, 6: partialBuf });
  const bgDrop = bg(dropPipe, { 0: uniBuf, 1: heightBuf, 2: dropBuf, 3: rainAcc, 4: waterA });
  const bgTerrain = bg(terrainPipe, { 0: uniBuf, 1: heightBuf, 8: diffBuf });
  const bgWater = Object.fromEntries(Object.entries(waterPipes).map(([k, p]) => [k, bg(p, { 0: uniBuf, 1: heightBuf, 4: waterA })]));
  const bgRain = bg(rainPipe, { 0: uniBuf, 2: dropBuf });

  // ---------- 状态 ----------
  const opt = {
    edge: "closed",        // closed：图外当墙；open：流到图边的水离开
    sim: "pingpong",       // pingpong：两块 buffer 交替；inplace：一块 buffer 原地改
    diag: false,           // 对照实验：标出两种算法结果不同的格子
    wg: "16x16",           // 水流计算那一步的工作组尺寸：16x16 / 8x8
    draw: "normal",        // normal / waterfirst / opaque
    substeps: 128,         // 每步算几次水流（偶数）
    exag: 1.5, heavy: 0, raining: true, rainScale: 1,   // rainScale：每颗雨带的水按比例缩放
    cam: { yaw: -0.8, pitch: 0.4, dist: 25, tx: 0, ty: 1.2, tz: 0 },
    sun: [-0.55, 0.6, 0.5],
    clear: [0.33, 0.38, 0.45],    // 背景色
    fog: [0.33, 0.38, 0.45], fogK: 0.018,
    camera: null,                 // 短片用：直接给 { M, eye }，不用 cam 算
  };
  let frame = 0, reading = false, depthTex = null;
  let rnd = seed >>> 0 || 1;
  const rand = () => { rnd = (rnd * 1664525 + 1013904223) >>> 0; return rnd / 4294967296; };

  function reset() {
    const init = new Float32Array(drops * 8);
    for (let i = 0; i < drops; i++) init[i * 8 + 3] = rand() * 3;   // 等一会儿再落
    device.queue.writeBuffer(dropBuf, 0, init);
    const zero = new Float32Array(G * G);
    for (const b of [waterA, waterB, waterC, diffBuf]) device.queue.writeBuffer(b, 0, zero);
    device.queue.writeBuffer(rainAcc, 0, new Uint32Array(G * G));
  }
  reset();

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = a => { const l = Math.hypot(...a); return a.map(x => x / l); };
  function viewProj(aspect) {
    const c = opt.cam, target = [c.tx, c.ty, c.tz];
    const dist = c.dist * Math.max(1, 1.1 / aspect);                     // 竖屏时拉远
    const eye = [target[0] + dist * Math.cos(c.pitch) * Math.sin(c.yaw), target[1] + dist * Math.sin(c.pitch), target[2] + dist * Math.cos(c.pitch) * Math.cos(c.yaw)];
    const z = norm(sub(eye, target)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
    const V = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
    const f = 1 / Math.tan(Math.PI / 8), near = 0.3, far = 300;   // 第 9 篇 near 是 0.05；水面贴着地面，调大让深度更准
    const P = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0];
    const M = new Array(16).fill(0);
    for (let col = 0; col < 4; col++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) M[col * 4 + r] += P[k * 4 + r] * V[col * 4 + k];
    return { M, eye };
  }

  function writeUniforms(dt, w, h) {
    const { M, eye } = opt.camera || viewProj(w / h);
    uf.set(M, 0); uf.set(eye, 16); uf[19] = dt;
    uf.set(norm(opt.sun), 20); uf[23] = EXTENT;
    uf[24] = hmin; uf[25] = opt.exag; uf[26] = opt.heavy; uf[27] = 0;
    uf[28] = w; uf[29] = h; uu[30] = drops; uu[31] = frame++;
    uf[32] = rainDepth * opt.rainScale; uu[33] = opt.edge === "open" ? 1 : 0; uf[34] = opt.raining ? 1 : 0; uf[35] = opt.diag ? 1 : 0;
    uf.set(opt.fog, 36); uf[39] = opt.fogK;
    device.queue.writeBuffer(uniBuf, 0, uni);
  }

  function encodeSim(enc) {
    const st = steps[opt.wg];
    if (opt.diag) enc.copyBufferToBuffer(waterA, 0, waterC, 0, G * G * 4);
    const cp = enc.beginComputePass();
    if (opt.diag) {                         // 同一个起点：A→B 是两块 buffer 的结果，C 原地改一次
      cp.setPipeline(st.pp); cp.setBindGroup(0, st.AB); cp.dispatchWorkgroups(G / st.WX, G / st.WY);
      cp.setPipeline(st.ip); cp.setBindGroup(0, st.IPdiag); cp.dispatchWorkgroups(G / st.WX, G / st.WY);
      cp.setPipeline(comparePipe); cp.setBindGroup(0, bgCompare); cp.dispatchWorkgroups(G * G / 256);
    }
    cp.setPipeline(absorbPipe); cp.setBindGroup(0, bgAbsorb); cp.dispatchWorkgroups(G * G / 256);
    const inplace = opt.sim === "inplace";
    cp.setPipeline(inplace ? st.ip : st.pp);
    for (let s = 0; s < opt.substeps; s++) {
      cp.setBindGroup(0, inplace ? st.IP : (s % 2 === 0 ? st.AB : st.BA));
      cp.dispatchWorkgroups(G / st.WX, G / st.WY);
    }
    cp.setPipeline(dropPipe); cp.setBindGroup(0, bgDrop); cp.dispatchWorkgroups(Math.ceil(drops / 256));
    cp.end();
  }

  function encodeDraw(enc, view, w, h) {
    if (!depthTex || depthTex.width !== w || depthTex.height !== h) {
      depthTex?.destroy();
      depthTex = device.createTexture({ size: [w, h], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    const [r, g, b] = opt.clear;
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view, clearValue: { r, g, b, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    const mode = opt.draw;
    const terrain = () => { pass.setPipeline(terrainPipe); pass.setBindGroup(0, bgTerrain); pass.setIndexBuffer(idxBuf, "uint32"); pass.drawIndexed(idx.length); };
    const water = () => { pass.setPipeline(waterPipes[mode]); pass.setBindGroup(0, bgWater[mode]); pass.setIndexBuffer(idxBuf, "uint32"); pass.drawIndexed(idx.length); };
    if (mode === "waterfirst") { water(); terrain(); } else { terrain(); water(); }
    pass.setPipeline(rainPipe); pass.setBindGroup(0, bgRain); pass.draw(6, drops);
    pass.end();
  }

  // 走一步。view 不给就只算不画（短片往后跳时补算用）；read 为 true 时顺带读回总水量（异步，上一次没读完就跳过）
  function step(dt, { view = null, width = 1, height = 1, read = false } = {}) {
    writeUniforms(dt, width, height);
    const enc = device.createCommandEncoder();
    encodeSim(enc);
    const doRead = read && !reading;
    if (doRead) {
      const cp = enc.beginComputePass();
      cp.setPipeline(reducePipe); cp.setBindGroup(0, bgReduce); cp.dispatchWorkgroups(WG_SUM);
      cp.end();
      enc.copyBufferToBuffer(partialBuf, 0, readBuf, 0, WG_SUM * 8);
    }
    if (view) encodeDraw(enc, view, width, height);
    device.queue.submit([enc.finish()]);
    if (!doRead) return null;
    reading = true;
    return readBuf.mapAsync(GPUMapMode.READ).then(() => {
      const p = new Float32Array(readBuf.getMappedRange());
      let sum = 0, mx = 0;
      for (let i = 0; i < WG_SUM; i++) { sum += p[i * 2]; mx = Math.max(mx, p[i * 2 + 1]); }
      readBuf.unmap(); reading = false;
      return { volume: sum * CELL_M * CELL_M, maxDepth: mx };
    }, e => { reading = false; throw e; });
  }

  // 只画不算（短片里模拟停住的时候用）。uniform 里的 frame 不加，不影响后面的雨
  function draw(view, width, height) {
    writeUniforms(0, width, height); frame--;
    const enc = device.createCommandEncoder();
    encodeDraw(enc, view, width, height);
    device.queue.submit([enc.finish()]);
  }

  // 对照实验用：读回差异图，按行统计标红的格子（> 0.98 = 最近一步标上的）
  async function readDiff() {
    const rb = buf(G * G * 4, S.MAP_READ | S.COPY_DST);
    const e = device.createCommandEncoder(); e.copyBufferToBuffer(diffBuf, 0, rb, 0, G * G * 4); device.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ); const a = new Float32Array(rb.getMappedRange()).slice(); rb.destroy();
    const rows = new Array(G).fill(0), cols = new Array(G).fill(0); let n = 0;
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) if (a[j * G + i] > 0.98) { rows[j]++; cols[i]++; n++; }
    return { n, rows, cols };
  }

  // 测试用：在 (x0, y0) 起 r×r 个格子里放一块 depth 米深的水
  function pour(x0, y0, r, depth) {
    const row = new Float32Array(r).fill(depth);
    for (let j = y0; j < y0 + r; j++) for (const b of [waterA, waterB]) device.queue.writeBuffer(b, (j * G + x0) * 4, row);
  }

  return { opt, step, draw, reset, readDiff, pour, viewProj, hmin, hmax, drops, rainDepth, get frame() { return frame; } };
}
