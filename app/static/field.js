// Arka plan: düzensiz yuvarlak grenler gerçek fotoğrafı, dizili kare pikseller yapay görseli anlatır.
const field = (() => {
  const canvas = document.getElementById("field");
  const gl = canvas.getContext("webgl", { alpha: true, antialias: false, powerPreference: "low-power" });
  if (!gl) return { set() {}, burst() {}, recolor() {} };

  const VERT = "attribute vec2 a; void main() { gl_Position = vec4(a, 0., 1.); }";
  const FRAG = `
    precision highp float;
    uniform vec2 res, mouse, origin;
    uniform float phase, morph, ring, amp, cell;
    uniform vec3 color;
    float hash(vec2 p) { p = fract(p * vec2(.1031, .1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
    float noise(vec2 p) {
      vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
      return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
    }
    void main() {
      vec2 p = vec2(gl_FragCoord.x, res.y - gl_FragCoord.y);
      vec2 id = floor(p / cell);
      vec2 jitter = (vec2(hash(id + 7.), hash(id + 91.)) - .5) * .32 * (1. - morph);
      vec2 c = (id + .5 + jitter) * cell;
      float n = noise(id * .085 + vec2(phase, phase * .6)) * .68 + noise(id * .24 - phase * .8) * .32;
      float s = smoothstep(.34, .86, n);
      float m = distance(c, mouse) / (7. * cell);
      s += .5 * exp(-m * m);
      if (ring < 1.) {
        float d = (distance(c, origin) - ring * length(res)) / (4.5 * cell);
        s += exp(-d * d) * (1. - ring);
      }
      s = clamp(s, 0., 1.);
      vec2 q = abs(p - c);
      float shape = mix(length(q), max(q.x, q.y), morph);
      float r = cell * (.035 + .28 * s);
      float a = smoothstep(r + .8, r - .8, shape) * amp * (.3 + .7 * s);
      // Üstteki menü ve alttaki dipnot okunaklı kalsın diye desen kenarlarda söner.
      a *= smoothstep(1.5 * cell, 5. * cell, p.y) * smoothstep(1.5 * cell, 5. * cell, res.y - p.y);
      gl_FragColor = vec4(color * a, a);
    }`;

  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.warn("Arka plan çizilemedi", gl.getProgramInfoLog(program));
    return { set() {}, burst() {}, recolor() {} };
  }
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.bindAttribLocation(program, 0, "a");
  gl.vertexAttribPointer(gl.getAttribLocation(program, "a"), 2, gl.FLOAT, false, 0, 0);
  const u = Object.fromEntries(["res", "mouse", "origin", "phase", "morph", "ring", "amp", "cell", "color"]
    .map((n) => [n, gl.getUniformLocation(program, n)]));

  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const MORPH = { idle: .5, busy: .5, real: 0, ai: 1, unsure: .5, notphoto: .5 };
  const now = { morph: .5, speed: .06, color: null, amp: .3 };
  const mouse = { x: -9999, y: -9999, tx: -9999, ty: -9999 };
  let mode = "idle", target, phase = 3, ring = 1, origin = [0, 0], scale = 1, last = 0;

  function recolor() {
    const style = getComputedStyle(document.documentElement);
    const name = ["real", "ai", "unsure"].includes(mode) ? `--${mode}` : "--grain";
    const hex = style.getPropertyValue(name).trim().slice(1);
    target = {
      color: [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255),
      amp: Number(style.getPropertyValue("--grain-amp")),
    };
    now.color ??= target.color;
    if (still.matches) draw(true);
  }

  function resize() {
    // Büyük ekranlarda ekran kartını yormamak için çözünürlük sınırlı.
    scale = Math.min(devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(innerWidth * scale);
    canvas.height = Math.round(innerHeight * scale);
    gl.viewport(0, 0, canvas.width, canvas.height);
    if (still.matches && target) draw(true);
  }

  function draw(jump) {
    const k = jump ? 1 : .07;
    now.morph += (MORPH[mode] - now.morph) * k;
    now.amp += (target.amp - now.amp) * k;
    now.color = now.color.map((v, i) => v + (target.color[i] - v) * k);
    gl.uniform2f(u.res, canvas.width, canvas.height);
    gl.uniform2f(u.mouse, mouse.x * scale, mouse.y * scale);
    gl.uniform2f(u.origin, origin[0] * scale, origin[1] * scale);
    gl.uniform1f(u.phase, phase);
    gl.uniform1f(u.morph, now.morph);
    gl.uniform1f(u.ring, ring);
    gl.uniform1f(u.amp, now.amp);
    gl.uniform1f(u.cell, 24 * scale);
    gl.uniform3fv(u.color, now.color);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function frame(t) {
    if (still.matches) return;
    requestAnimationFrame(frame);
    if (t - last < 30) return;
    const dt = Math.min((t - last) / 1000, .1);
    last = t;
    now.speed += ((mode === "busy" ? .9 : .07) - now.speed) * .08;
    phase += now.speed * dt;
    ring = Math.min(1, ring + dt / 1.3);
    mouse.x += (mouse.tx - mouse.x) * .18;
    mouse.y += (mouse.ty - mouse.y) * .18;
    draw();
  }

  addEventListener("resize", resize);
  addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    if (mouse.tx < -999) { mouse.x = e.clientX; mouse.y = e.clientY; }
    mouse.tx = e.clientX; mouse.ty = e.clientY;
  });
  document.documentElement.addEventListener("pointerleave", () => { mouse.tx = mouse.ty = mouse.x = mouse.y = -9999; });
  still.addEventListener("change", () => { still.matches ? draw(true) : requestAnimationFrame(frame); });
  canvas.addEventListener("webglcontextlost", () => { canvas.hidden = true; });

  recolor();
  resize();
  requestAnimationFrame(frame);
  return {
    set(next) { mode = next; recolor(); },
    burst(x, y) { if (!still.matches) { origin = [x, y]; ring = 0; } },
    recolor,
  };
})();
