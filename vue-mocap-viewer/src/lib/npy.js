const MAGIC_BYTES = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];

function hasMagic(bytes) {
  if (bytes.length < 6) return false;
  for (let i = 0; i < 6; i += 1) {
    if (bytes[i] !== MAGIC_BYTES[i]) return false;
  }
  return true;
}

function decodeLatin1(bytes) {
  return new TextDecoder('latin1').decode(bytes);
}

function parseHeader(headerText) {
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  if (!descrMatch) {
    throw new Error(`NPY: 못 읽는 header (descr). header=${headerText}`);
  }

  const fortranMatch = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  if (!fortranMatch) {
    throw new Error(`NPY: 못 읽는 header (fortran_order). header=${headerText}`);
  }

  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^\)]*)\)/);
  if (!shapeMatch) {
    throw new Error(`NPY: 못 읽는 header (shape). header=${headerText}`);
  }

  const descr = descrMatch[1];
  const fortranOrder = fortranMatch[1] === 'True';

  const shapeRaw = shapeMatch[1]
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const shape = shapeRaw.map((n) => {
    const v = Number(n);
    if (!Number.isFinite(v)) {
      throw new Error(`NPY: shape 파싱 실패: ${shapeMatch[1]}`);
    }
    return v;
  });

  return { descr, fortranOrder, shape };
}

export function parseNpy(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);

  if (bytes.byteLength < 10) {
    throw new Error('NPY: 파일이 너무 작습니다.');
  }

  if (!hasMagic(bytes)) {
    const got = Array.from(bytes.subarray(0, 6))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join(' ');
    throw new Error(`NPY: magic 불일치. bytes=${got}`);
  }

  const view = new DataView(arrayBuffer);
  const major = view.getUint8(6);
  const minor = view.getUint8(7);

  let headerLen;
  let headerStart;
  if (major === 1 && minor === 0) {
    headerLen = view.getUint16(8, true);
    headerStart = 10;
  } else if ((major === 2 || major === 3) && minor === 0) {
    headerLen = view.getUint32(8, true);
    headerStart = 12;
  } else {
    throw new Error(`NPY: 지원하지 않는 버전: ${major}.${minor}`);
  }

  const headerText = decodeLatin1(bytes.subarray(headerStart, headerStart + headerLen));
  const header = parseHeader(headerText);

  const dataOffset = headerStart + headerLen;

  let data;
  if (header.descr === '<f4') {
    if (dataOffset % 4 !== 0) {
      const sliced = arrayBuffer.slice(dataOffset);
      data = new Float32Array(sliced);
    } else {
      data = new Float32Array(arrayBuffer, dataOffset);
    }
  } else if (header.descr === '<f8') {
    if (dataOffset % 8 !== 0) {
      const sliced = arrayBuffer.slice(dataOffset);
      data = new Float64Array(sliced);
    } else {
      data = new Float64Array(arrayBuffer, dataOffset);
    }
  } else {
    throw new Error(`NPY: 지원하지 않는 dtype(descr): ${header.descr}`);
  }

  return {
    ...header,
    major,
    minor,
    data,
  };
}
