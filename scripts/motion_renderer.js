const vertexSource = `#version 300 es
  in vec3 vertex;
  uniform mat3 camera;
  uniform vec3 center;
  uniform vec2 fit;
  uniform float stepSize;
  out vec3 view;
  void main() {
    view = camera * (stepSize * vertex - center);
    gl_Position = vec4(fit * view.xy, -0.25 * view.z, 1.0);
  }`;
const fragmentSource = `#version 300 es
  precision highp float;
  in vec3 view;
  uniform vec3 color;
  out vec4 pixel;
  void main() {
    vec3 normal = normalize(cross(dFdx(view), dFdy(view)));
    float light = max(0.0, dot(normal, normalize(vec3(-0.5, 0.7, 1.0))));
    pixel = vec4(color * (0.44 + 0.56 * light), 1.0);
  }`;

function bytes(base64) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(base64);
  const binary = atob(base64);
  const result = new Uint8Array(binary.length);
  for (let i = 0; i < result.length; i++) result[i] = binary.charCodeAt(i);
  return result;
}

async function unpack(packed, vertexCount, frameCount) {
  const raw = new Blob([bytes(packed.data)]).stream().pipeThrough(new DecompressionStream('gzip'));
  const values = new Int16Array(await new Response(raw).arrayBuffer());
  const frameSize = vertexCount * 3;
  if (values.length !== frameCount * frameSize) throw new Error('Incomplete vertex data.');
  for (let i = frameSize; i < values.length; i++) values[i] += values[i - frameSize];
  return {values, step: packed.step};
}

// Compile once, then bind a set of mesh indices for each active window.
function createRenderer(canvas) {
  const gl = canvas.getContext('webgl2', {
    antialias: true, alpha: false, preserveDrawingBuffer: !canvas.isConnected
  });
  if (!gl) throw new Error('WebGL 2 is required to display the motion meshes.');
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(23 / 255, 33 / 255, 44 / 255, 1);

  const vertexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
  const vertex = gl.getAttribLocation(program, 'vertex');
  gl.enableVertexAttribArray(vertex);
  gl.vertexAttribPointer(vertex, 3, gl.SHORT, false, 0, 0);
  const cameraUniform = gl.getUniformLocation(program, 'camera');
  const centerUniform = gl.getUniformLocation(program, 'center');
  const fitUniform = gl.getUniformLocation(program, 'fit');
  const stepUniform = gl.getUniformLocation(program, 'stepSize');
  const colorUniform = gl.getUniformLocation(program, 'color');
  return function prepare(data) {
    const faces = data.faces.map(encoded => new Uint32Array(bytes(encoded).buffer));
    const elements = faces.map(indices => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
      return buffer;
    });
    const colors = [[.38, .49, .59], [.53, .72, .73], [.94, .71, .43], [.91, .57, .71]];

    function draw(mesh) {
      if (!faces[mesh].length) return;
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, elements[mesh]);
      gl.uniform3fv(colorUniform, colors[mesh]);
      gl.drawElements(gl.TRIANGLES, faces[mesh].length, gl.UNSIGNED_INT, 0);
    }

    function render(target, camera, zoom, frame, object, hand, center = [0, 0, 0]) {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(target.clientWidth * ratio));
      const height = Math.max(1, Math.round(target.clientHeight * ratio));
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix3fv(cameraUniform, false, camera);
      gl.uniform3fv(centerUniform, center);
      const size = Math.min(width, height) * 0.90 * zoom;
      gl.uniform2f(fitUniform, size / width, size / height);
      gl.uniform1f(stepUniform, object.step / data.extent);
      const objectSize = data.objectCount * 3;
      gl.bufferData(gl.ARRAY_BUFFER, object.values.subarray(frame * objectSize, (frame + 1) * objectSize), gl.DYNAMIC_DRAW);
      draw(0);
      draw(1);
      gl.uniform1f(stepUniform, hand.step / data.extent);
      const handSize = 778 * 3;
      for (let side = 0; side < 2; side++) {
        const start = (frame * 2 + side) * handSize;
        gl.bufferData(gl.ARRAY_BUFFER, hand.values.subarray(start, start + handSize), gl.DYNAMIC_DRAW);
        draw(2 + side);
      }
      // A gallery copies each panel from one shared WebGL context.
      if (target !== canvas) {
        if (target.width !== width) target.width = width;
        if (target.height !== height) target.height = height;
        target.getContext('2d', {alpha: false}).drawImage(canvas, 0, 0);
      }
    }
    render.dispose = () => elements.forEach(buffer => gl.deleteBuffer(buffer));
    return render;
  };
}
