export function lookAt(eye, center, up) {
  const z = normalize([eye[0]-center[0], eye[1]-center[1], eye[2]-center[2]]);
  const x = normalize(cross(up, z));
  const y = cross(z, x);
  return [
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x,eye), -dot(y,eye), -dot(z,eye), 1,
  ];
}

export function perspective(fov, aspect, near, far) {
  const f  = 1 / Math.tan(fov / 2);
  const nf = 1 / (near - far);
  return [
    f/aspect, 0, 0,                   0,
    0,        f, 0,                   0,
    0,        0, (far+near)*nf,      -1,
    0,        0, 2*far*near*nf,       0,
  ];
}

export function multiplyMat4(a, b) {
  const out = new Array(16);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++)
      out[i*4+j] = a[i*4+0]*b[0*4+j] + a[i*4+1]*b[1*4+j]
                 + a[i*4+2]*b[2*4+j] + a[i*4+3]*b[3*4+j];
  return out;
}

export function normalize(v) {
  const len = Math.sqrt(v[0]**2 + v[1]**2 + v[2]**2);
  return len === 0 ? [0,0,0] : [v[0]/len, v[1]/len, v[2]/len];
}

export function cross(a, b) {
  return [
    a[1]*b[2] - a[2]*b[1],
    a[2]*b[0] - a[0]*b[2],
    a[0]*b[1] - a[1]*b[0],
  ];
}

export function dot(a, b) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
