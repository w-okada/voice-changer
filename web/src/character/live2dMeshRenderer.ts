/**
 * GPU WebGL 2.5D Live Mesh Deformer for Illustrated Anime Portraits.
 *
 * Deforms single-image `.webp`/`.png` character portraits on a 36×36 (2,592-triangle)
 * textured mesh so browser visitors see genuine Live2D-class stereoscopic head turn,
 * independent hair/side-lock/braid/fox-ear spring physics, gusting breeze, organic
 * shoulder/chest breathing, blink/smile articulation, and voice-reactive jaw motion
 * from the very first frame — with zero extra asset downloads.
 *
 * Strictly adheres to GLSL ES 1.00 portability invariants across ANGLE (D3D11/Metal),
 * Desktop GL, and Mobile GPUs:
 *  - Never calls `pow(x, y)` on signed bases (`sq(v) = v * v` instead).
 *  - Every `smoothstep(edge0, edge1, x)` strictly obeys `edge0 < edge1`.
 */

export interface Live2DMeshUniforms {
  yaw: number;
  pitch: number;
  roll: number;
  hairRoot: number;
  hairMid: number;
  hairTip: number;
  earLeft: number;
  earRight: number;
  windX: number;
  breath: number;
  bounce: number;
  bodySwayX: number;
  blink: number;
  smile: number;
  mouth: number;
  blush: number;
  waveAmount: number;
  waveSwing: number;
  timeSec: number;
}

const GRID_N = 36;
const MESH_CANVAS_SIZE = 1024;

const VERTEX_SHADER = `
precision highp float;

attribute vec2 a_uv;
varying vec2 v_uv;

uniform float u_aspect;
uniform float u_yaw;
uniform float u_pitch;
uniform float u_roll;
uniform float u_hairRoot;
uniform float u_hairMid;
uniform float u_hairTip;
uniform float u_earL;
uniform float u_earR;
uniform float u_windX;
uniform float u_breath;
uniform float u_bounce;
uniform float u_bodySwayX;
uniform float u_blink;
uniform float u_smile;
uniform float u_mouth;
uniform float u_waveAmt;
uniform float u_waveSwing;
uniform float u_time;

float sq(float v) {
  return v * v;
}

void main() {
  vec2 uv = a_uv;
  v_uv = uv;

  // Normalized portrait space centered horizontally, anchored near bottom bust edge
  float x = uv.x - 0.5;
  float y = uv.y;

  // Bottom anchor weight: keeps bottom edge of bust grounded cleanly on stage
  float bottomFree = 1.0 - smoothstep(0.78, 0.995, y);

  // 1. Face & Crown 2.5D Depth Masks (head centered around (0.5, 0.43))
  vec2 faceDelta = vec2(x * 1.35, (y - 0.43) * 1.45);
  float faceR2 = dot(faceDelta, faceDelta);
  float faceMask = exp(-faceR2 * 5.2);       // Inner face features (eyes, nose, mouth)
  float headMask = exp(-faceR2 * 2.1);       // Whole head + crown + bangs
  float backDepthMask = clamp(headMask - faceMask * 0.85, 0.0, 1.0);

  // 2. Stereoscopic 2.5D Perspective Head Turn & Pitch
  // Nose/face advances with yaw/pitch while back of head/hair counter-parallaxes!
  float depthShiftX = (faceMask * 0.048 + headMask * 0.022 - backDepthMask * 0.018) * u_yaw;
  float depthShiftY = (faceMask * 0.034 + headMask * 0.016 - backDepthMask * 0.012) * u_pitch;

  // Subtle 3D foreshortening on the receding side of the face when turning
  float sideSign = x >= 0.0 ? 1.0 : -1.0;
  float foreshorten = -abs(x) * x * u_yaw * 0.085 * headMask;

  // 3. Head Roll around neck pivot (0.5, 0.58)
  float neckWeight = 1.0 - smoothstep(0.48, 0.76, y);
  float rollAngle = (u_roll * 0.24 - u_waveAmt * 0.06 + u_waveSwing * 0.018) * neckWeight;
  vec2 pivot = vec2(0.0, 0.58);
  vec2 relHead = vec2(x, y) - pivot;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  vec2 rotHead = vec2(relHead.x * cr - relHead.y * sr, relHead.x * sr + relHead.y * cr) + pivot;
  float rollDx = rotHead.x - x;
  float rollDy = rotHead.y - y;

  // 4. Independent Hair, Side-Locks, Braid & Kitsune/Neko Ear Pendulum Physics
  // Outer lateral regions away from the central facial oval swing freely!
  float lateralMask = smoothstep(0.13, 0.30, abs(x)) * (1.0 - faceMask * 0.92);

  // Ear / upper horn / twin-tail root zone (y in 0.18 .. 0.54, wide lateral)
  float earBand = exp(-sq((y - 0.38) / 0.14)) * smoothstep(0.18, 0.34, abs(x));
  float sideEarFlick = x < 0.0 ? u_earL : u_earR;
  float earDx = earBand * (u_hairRoot * 0.014 + sideEarFlick * sideSign * 0.012);
  float earDy = earBand * (-abs(sideEarFlick) * 0.018 - u_bounce * 0.014);

  // Progressive 3-link hair chain down the portrait height + traveling wind ripple
  float hairUpper = smoothstep(0.14, 0.35, y) * (1.0 - smoothstep(0.45, 0.68, y));
  float hairMiddle = smoothstep(0.32, 0.56, y) * (1.0 - smoothstep(0.65, 0.88, y));
  float hairLower = smoothstep(0.50, 0.82, y);
  float strandWave = sin(u_time * 2.9 + y * 9.0 + x * 5.0) * u_windX * 0.008;

  float hairSwing =
    (hairUpper * u_hairRoot * 0.012 +
     hairMiddle * u_hairMid * 0.022 +
     hairLower * u_hairTip * 0.032 +
     strandWave) * lateralMask * bottomFree;

  // 5. Breathing Shoulders & Chest + Torso Sway + Bounce
  float torsoMask = smoothstep(0.54, 0.78, y) * bottomFree;
  float shoulderLift = -u_breath * 0.014 * smoothstep(0.52, 0.72, y) * bottomFree;
  float chestExpandX = x * u_breath * 0.022 * torsoMask;
  float bodySwayDx = (u_bodySwayX * 0.022 - u_waveAmt * 0.014 + u_waveSwing * 0.008) * bottomFree;
  float bounceDy = -u_bounce * 0.022 * (1.0 - smoothstep(0.35, 0.98, y));

  // 6. Subtle Live2D Eyelid Blink / Smile Squint & Voice Jaw Articulation
  // Eye band sits near y ≈ 0.43; upper lid gently descends toward 0.445 during blink
  float eyeHoriz = smoothstep(0.03, 0.08, abs(x)) * (1.0 - smoothstep(0.20, 0.27, abs(x)));
  float upperLidBand = exp(-sq((y - 0.405) / 0.032)) * eyeHoriz;
  float lowerLidBand = exp(-sq((y - 0.455) / 0.028)) * eyeHoriz;
  float lidClose = clamp(max(u_blink, u_smile * 0.55), 0.0, 1.0);
  float blinkDy = upperLidBand * lidClose * 0.016 - lowerLidBand * u_smile * 0.008;

  // Lower jaw & chin subtly drop when speaking / testing Voice Changer
  float jawMask = exp(-sq(x / 0.14)) * smoothstep(0.49, 0.55, y) * (1.0 - smoothstep(0.62, 0.72, y));
  float jawDy = jawMask * u_mouth * 0.016;

  float finalX =
    x +
    (depthShiftX + foreshorten + rollDx) * bottomFree +
    earDx +
    hairSwing +
    chestExpandX +
    bodySwayDx;

  float finalY =
    y +
    (depthShiftY + rollDy) * bottomFree +
    earDy +
    shoulderLift +
    bounceDy +
    blinkDy +
    jawDy;

  // Map portrait aspect cleanly inside [-0.96 .. 0.96] clip quad anchored near bottom
  float scaleX = u_aspect <= 1.0 ? 0.95 * u_aspect : 0.95;
  float scaleY = u_aspect <= 1.0 ? 0.95 : 0.95 / u_aspect;

  float clipX = finalX * 2.0 * scaleX;
  // Anchor bottom near -0.98 so bust sits naturally at the bottom of the stage
  float clipY = -0.98 + (1.0 - finalY) * 2.0 * scaleY;

  gl_Position = vec4(clipX, clipY, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `
precision mediump float;
varying vec2 v_uv;

uniform sampler2D u_tex;
uniform float u_blush;
uniform float u_mouth;

float sq(float v) {
  return v * v;
}

void main() {
  if (v_uv.x < 0.001 || v_uv.x > 0.999 || v_uv.y < 0.001 || v_uv.y > 0.999) {
    discard;
  }
  vec4 tex = texture2D(u_tex, v_uv);
  if (tex.a < 0.004) {
    discard;
  }

  // Soft anime cheek warmth on left & right cheeks when blushing / smiling
  float cheekL = exp(-(sq((v_uv.x - 0.39) / 0.055) + sq((v_uv.y - 0.485) / 0.038)));
  float cheekR = exp(-(sq((v_uv.x - 0.61) / 0.055) + sq((v_uv.y - 0.485) / 0.038)));
  float blushMask = (cheekL + cheekR) * u_blush * 0.24;

  // Subtle warm inner-lip highlight/shadow modulation when speaking
  float lipSpot = exp(-(sq((v_uv.x - 0.5) / 0.032) + sq((v_uv.y - 0.535) / 0.016)));
  float lipShade = lipSpot * u_mouth * 0.16;

  // Texture is premultiplied-alpha; scale tint by tex.a to preserve crisp edges
  vec3 rgb = tex.rgb * (1.0 - lipShade);
  rgb = mix(rgb, vec3(1.0, 0.42, 0.60) * tex.a, blushMask);

  gl_FragColor = vec4(rgb, tex.a);
}
`;

function compileShader(gl: WebGLRenderingContext, type: number, source: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

export const LIVE2D_VERTEX_SHADER_SOURCE = VERTEX_SHADER;
export const LIVE2D_FRAGMENT_SHADER_SOURCE = FRAGMENT_SHADER;

class Live2DMeshRenderer {
  private canvas: HTMLCanvasElement | null = null;
  private gl: WebGLRenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private uvBuffer: WebGLBuffer | null = null;
  private indexBuffer: WebGLBuffer | null = null;
  private indexCount = 0;
  private texture: WebGLTexture | null = null;
  private currentImage: HTMLImageElement | null = null;
  private currentImageSrc = '';
  private failed = false;

  private uniforms: Record<string, WebGLUniformLocation | null> = {};
  private aUvLoc = -1;

  private ensureInit(): boolean {
    if (this.failed) return false;
    if (this.gl && this.program && this.canvas) return true;
    if (typeof document === 'undefined') {
      this.failed = true;
      return false;
    }

    try {
      const canvas = document.createElement('canvas');
      canvas.width = MESH_CANVAS_SIZE;
      canvas.height = MESH_CANVAS_SIZE;
      const gl =
        (canvas.getContext('webgl', {
          alpha: true,
          premultipliedAlpha: true,
          antialias: true,
          preserveDrawingBuffer: true,
        }) as WebGLRenderingContext | null) ?? null;

      if (!gl) {
        this.failed = true;
        return false;
      }

      const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
      if (!vs || !fs) {
        this.failed = true;
        return false;
      }

      const program = gl.createProgram();
      if (!program) {
        this.failed = true;
        return false;
      }
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        this.failed = true;
        return false;
      }

      // Build (GRID_N + 1)^2 UV grid and indexed triangles
      const cols = GRID_N + 1;
      const uvs = new Float32Array(cols * cols * 2);
      let ptr = 0;
      for (let r = 0; r <= GRID_N; r++) {
        const v = r / GRID_N;
        for (let c = 0; c <= GRID_N; c++) {
          uvs[ptr++] = c / GRID_N;
          uvs[ptr++] = v;
        }
      }

      const indices = new Uint16Array(GRID_N * GRID_N * 6);
      let idx = 0;
      for (let r = 0; r < GRID_N; r++) {
        for (let c = 0; c < GRID_N; c++) {
          const i0 = r * cols + c;
          const i1 = i0 + 1;
          const i2 = i0 + cols;
          const i3 = i2 + 1;
          indices[idx++] = i0;
          indices[idx++] = i2;
          indices[idx++] = i1;
          indices[idx++] = i1;
          indices[idx++] = i2;
          indices[idx++] = i3;
        }
      }

      const uvBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

      const idxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      const names = [
        'u_tex',
        'u_aspect',
        'u_yaw',
        'u_pitch',
        'u_roll',
        'u_hairRoot',
        'u_hairMid',
        'u_hairTip',
        'u_earL',
        'u_earR',
        'u_windX',
        'u_breath',
        'u_bounce',
        'u_bodySwayX',
        'u_blink',
        'u_smile',
        'u_mouth',
        'u_blush',
        'u_waveAmt',
        'u_waveSwing',
        'u_time',
      ];
      for (const n of names) {
        this.uniforms[n] = gl.getUniformLocation(program, n);
      }
      this.aUvLoc = gl.getAttribLocation(program, 'a_uv');

      this.canvas = canvas;
      this.gl = gl;
      this.program = program;
      this.uvBuffer = uvBuf;
      this.indexBuffer = idxBuf;
      this.indexCount = indices.length;
      this.texture = tex;
      return true;
    } catch {
      this.failed = true;
      return false;
    }
  }

  renderPortrait(image: HTMLImageElement, u: Live2DMeshUniforms): HTMLCanvasElement | null {
    if (!this.ensureInit() || !this.gl || !this.program || !this.canvas || !this.texture) {
      return null;
    }
    const gl = this.gl;
    if (gl.isContextLost()) {
      this.gl = null;
      this.program = null;
      this.currentImage = null;
      this.currentImageSrc = '';
      return null;
    }

    gl.viewport(0, 0, MESH_CANVAS_SIZE, MESH_CANVAS_SIZE);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);

    if (this.currentImage !== image || this.currentImageSrc !== image.src) {
      try {
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 1);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
        this.currentImage = image;
        this.currentImageSrc = image.src;
      } catch {
        return null;
      }
    }

    const aspect = image.naturalWidth / Math.max(image.naturalHeight, 1);
    gl.uniform1i(this.uniforms['u_tex'] ?? null, 0);
    gl.uniform1f(this.uniforms['u_aspect'] ?? null, aspect);
    gl.uniform1f(this.uniforms['u_yaw'] ?? null, u.yaw);
    gl.uniform1f(this.uniforms['u_pitch'] ?? null, u.pitch);
    gl.uniform1f(this.uniforms['u_roll'] ?? null, u.roll);
    gl.uniform1f(this.uniforms['u_hairRoot'] ?? null, u.hairRoot);
    gl.uniform1f(this.uniforms['u_hairMid'] ?? null, u.hairMid);
    gl.uniform1f(this.uniforms['u_hairTip'] ?? null, u.hairTip);
    gl.uniform1f(this.uniforms['u_earL'] ?? null, u.earLeft);
    gl.uniform1f(this.uniforms['u_earR'] ?? null, u.earRight);
    gl.uniform1f(this.uniforms['u_windX'] ?? null, u.windX);
    gl.uniform1f(this.uniforms['u_breath'] ?? null, u.breath);
    gl.uniform1f(this.uniforms['u_bounce'] ?? null, u.bounce);
    gl.uniform1f(this.uniforms['u_bodySwayX'] ?? null, u.bodySwayX);
    gl.uniform1f(this.uniforms['u_blink'] ?? null, u.blink);
    gl.uniform1f(this.uniforms['u_smile'] ?? null, u.smile);
    gl.uniform1f(this.uniforms['u_mouth'] ?? null, u.mouth);
    gl.uniform1f(this.uniforms['u_blush'] ?? null, u.blush);
    gl.uniform1f(this.uniforms['u_waveAmt'] ?? null, u.waveAmount);
    gl.uniform1f(this.uniforms['u_waveSwing'] ?? null, u.waveSwing);
    gl.uniform1f(this.uniforms['u_time'] ?? null, u.timeSec);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
    if (this.aUvLoc >= 0) {
      gl.enableVertexAttribArray(this.aUvLoc);
      gl.vertexAttribPointer(this.aUvLoc, 2, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuffer);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_SHORT, 0);

    return this.canvas;
  }
}

let sharedRenderer: Live2DMeshRenderer | null = null;

export function getSharedLive2DMeshRenderer(): Live2DMeshRenderer {
  if (!sharedRenderer) {
    sharedRenderer = new Live2DMeshRenderer();
  }
  return sharedRenderer;
}
