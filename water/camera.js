import { lookAt, perspective, multiplyMat4 } from './math.js';

const camera = {
  target: [0, 0, 0],
  radius: 2.5,
  theta:  Math.PI * 0.25,
  phi:    Math.PI * 0.3,
};
const mouse = { down: false, lastX: 0, lastY: 0 };

export function initCameraInput(canvas) {
  canvas.addEventListener('mousedown', e => {
    mouse.down  = true;
    mouse.lastX = e.clientX;
    mouse.lastY = e.clientY;
  });
  window.addEventListener('mouseup', () => mouse.down = false);
  window.addEventListener('mousemove', e => {
    if (!mouse.down) return;
    camera.theta -= (e.clientX - mouse.lastX) * 0.01;
    camera.phi   -= (e.clientY - mouse.lastY) * 0.01;
    camera.phi    = Math.max(0.1, Math.min(Math.PI - 0.1, camera.phi));
    mouse.lastX   = e.clientX;
    mouse.lastY   = e.clientY;
  });
  canvas.addEventListener('wheel', e => {
    camera.radius *= 1 + e.deltaY * 0.001;
    camera.radius  = Math.max(0.5, Math.min(10, camera.radius));
  }, { passive: true });
}

// Uploads MVP / view / proj / lightDir / particleRadius to the render uniform buffer.
export function writeRenderUniforms(device, canvas, buffer) {
  const { target, radius, theta, phi } = camera;
  const eye = [
    target[0] + radius * Math.sin(phi) * Math.cos(theta),
    target[1] + radius * Math.cos(phi),
    target[2] + radius * Math.sin(phi) * Math.sin(theta),
  ];

  const view   = lookAt(eye, target, [0, 1, 0]);
  const aspect = canvas.width / canvas.height;
  const proj   = perspective(45 * Math.PI / 180, aspect, 0.1, 100);
  const vp     = multiplyMat4(proj, view);

  const data = new Float32Array(52); // 208 bytes
  data.set(vp,   0);
  data.set(view, 16);
  data.set(proj, 32);
  data[48] = 0.5; data[49] = 1.0; data[50] = 0.5; // lightDir
  data[51] = 0.020;                                 // particleRadius
  device.queue.writeBuffer(buffer, 0, data);
}
