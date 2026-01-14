<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

import { parseNpy } from '../lib/npy.js'
import {
  CONNECTIONS,
  TOTAL_LANDMARK_COUNT,
  fillLandmarkPositions,
  fillLineSegmentsPositions,
} from '../lib/mediapipe.js'

const MP = {
  NOSE: 0,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
  LEFT_HEEL: 29,
  RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31,
  RIGHT_FOOT_INDEX: 32,
}

const LH = 33
const RH = 54

const viewerEl = ref(null)

const seqStatus = ref('')
const modelStatus = ref('')
const statusText = computed(() => [seqStatus.value, modelStatus.value].filter(Boolean).join('\n'))

const isPlaying = ref(false)
const fps = ref(10)
const frameIndex = ref(0)

const scaleXY = ref(2.0)
const scaleZ = ref(1.0)

const centerXY = ref(true)
const flipY = ref(true)
const invertZ = ref(true)
const anchorHandsToWrists = ref(true)

const showPoints = ref(true)
const showSkeleton = ref(true)
const showModel = ref(true)

const modelScale = ref(1.0)

const followHips = ref(true)
const rootOffsetX = ref(0)
const rootOffsetY = ref(0)
const rootOffsetZ = ref(0)

const sequence = ref(null)
const frameCount = computed(() => (sequence.value ? sequence.value.shape?.[0] ?? 0 : 0))

let renderer
let scene
let camera
let controls
let resizeObserver
let lastResizeW = 0
let lastResizeH = 0

let rafId = 0
let lastTs = 0
let accumulator = 0

let pointsGeometry
let points
let lineGeometry
let lines

const landmarkPositions = new Float32Array(TOTAL_LANDMARK_COUNT * 3)
const linePositions = new Float32Array(CONNECTIONS.length * 2 * 3)

let modelRoot = null
let modelObjectUrl = null
let rig = null

const gltfLoader = new GLTFLoader()

const tmpV0 = new THREE.Vector3()
const tmpV1 = new THREE.Vector3()
const tmpV2 = new THREE.Vector3()
const tmpV3 = new THREE.Vector3()
const tmpV4 = new THREE.Vector3()
const tmpV5 = new THREE.Vector3()
const tmpV6 = new THREE.Vector3()

const tmpQ0 = new THREE.Quaternion()
const tmpQ1 = new THREE.Quaternion()
const tmpQ2 = new THREE.Quaternion()
const tmpQ3 = new THREE.Quaternion()

const tmpM0 = new THREE.Matrix4()

const EPS = 1e-10
const ARM_TWIST_WEIGHT = 0.85

const RIG_BONE_NAMES = [
  'J_Bip_C_Hips',
  'J_Bip_C_Spine',
  'J_Bip_C_Chest',
  'J_Bip_C_UpperChest',
  'J_Bip_C_Neck',
  'J_Bip_C_Head',

  'J_Bip_L_Shoulder',
  'J_Bip_L_UpperArm',
  'J_Bip_L_LowerArm',
  'J_Bip_L_Hand',
  'J_Bip_L_Thumb1',
  'J_Bip_L_Thumb2',
  'J_Bip_L_Thumb3',
  'J_Bip_L_Index1',
  'J_Bip_L_Index2',
  'J_Bip_L_Index3',
  'J_Bip_L_Middle1',
  'J_Bip_L_Middle2',
  'J_Bip_L_Middle3',
  'J_Bip_L_Ring1',
  'J_Bip_L_Ring2',
  'J_Bip_L_Ring3',
  'J_Bip_L_Little1',
  'J_Bip_L_Little2',
  'J_Bip_L_Little3',
  'J_Bip_L_UpperLeg',
  'J_Bip_L_LowerLeg',
  'J_Bip_L_Foot',
  'J_Bip_L_ToeBase',

  'J_Bip_R_Shoulder',
  'J_Bip_R_UpperArm',
  'J_Bip_R_LowerArm',
  'J_Bip_R_Hand',
  'J_Bip_R_Thumb1',
  'J_Bip_R_Thumb2',
  'J_Bip_R_Thumb3',
  'J_Bip_R_Index1',
  'J_Bip_R_Index2',
  'J_Bip_R_Index3',
  'J_Bip_R_Middle1',
  'J_Bip_R_Middle2',
  'J_Bip_R_Middle3',
  'J_Bip_R_Ring1',
  'J_Bip_R_Ring2',
  'J_Bip_R_Ring3',
  'J_Bip_R_Little1',
  'J_Bip_R_Little2',
  'J_Bip_R_Little3',
  'J_Bip_R_UpperLeg',
  'J_Bip_R_LowerLeg',
  'J_Bip_R_Foot',
  'J_Bip_R_ToeBase',
]

function setSeqStatus(text) {
  seqStatus.value = text
}

function setModelStatus(text) {
  modelStatus.value = text
}

function clampFrameIndex(i) {
  const n = frameCount.value
  if (n <= 0) return 0
  return Math.min(Math.max(0, i), n - 1)
}

function readLandmark(positions, index, out) {
  const o = index * 3
  out.set(positions[o + 0], positions[o + 1], positions[o + 2])
  return out
}

function unitDirectionFromLandmarks(positions, fromIndex, toIndex, out) {
  readLandmark(positions, fromIndex, tmpV0)
  readLandmark(positions, toIndex, tmpV1)
  out.copy(tmpV1).sub(tmpV0)
  const lenSq = out.lengthSq()
  if (lenSq < EPS) return false
  out.multiplyScalar(1 / Math.sqrt(lenSq))
  return true
}

function anchorHandToPoseWrist(positions, poseWristIndex, handBaseIndex) {
  readLandmark(positions, poseWristIndex, tmpV0)
  readLandmark(positions, handBaseIndex + 0, tmpV1)

  tmpV2.copy(tmpV0).sub(tmpV1)

  if (tmpV2.lengthSq() < EPS) return

  for (let i = 0; i < 21; i += 1) {
    const idx = handBaseIndex + i
    const o = idx * 3
    positions[o + 0] += tmpV2.x
    positions[o + 1] += tmpV2.y
    positions[o + 2] += tmpV2.z
  }
}

function setBoneWorldQuaternion(bone, worldQuat) {
  const parent = bone.parent
  if (!parent) {
    bone.quaternion.copy(worldQuat)
    return
  }

  parent.getWorldQuaternion(tmpQ3)
  tmpQ3.invert()
  bone.quaternion.copy(tmpQ3.multiply(worldQuat))
}

function rotateBoneTowardDirection(bone, childBone, targetDirWorld, weight = 1) {
  bone.getWorldPosition(tmpV2)
  childBone.getWorldPosition(tmpV3)

  tmpV4.copy(tmpV3).sub(tmpV2)
  const lenSq = tmpV4.lengthSq()
  if (lenSq < EPS) return
  tmpV4.multiplyScalar(1 / Math.sqrt(lenSq))

  tmpQ0.setFromUnitVectors(tmpV4, targetDirWorld)

  if (weight !== 1) {
    tmpQ1.set(0, 0, 0, 1)
    tmpQ1.slerp(tmpQ0, weight)
    tmpQ0.copy(tmpQ1)
  }

  bone.getWorldQuaternion(tmpQ2)
  tmpQ2.premultiply(tmpQ0)
  setBoneWorldQuaternion(bone, tmpQ2)
}

function buildRig(root) {
  const byName = {}
  root.traverse((obj) => {
    if (obj.isBone && obj.name) byName[obj.name] = obj
  })

  const bones = {}
  const rest = {}
  const missing = []

  for (const name of RIG_BONE_NAMES) {
    const bone = byName[name]
    if (!bone) {
      missing.push(name)
      continue
    }

    bones[name] = bone
    rest[name] = {
      q: bone.quaternion.clone(),
      p: bone.position.clone(),
    }
  }

  const hips = bones.J_Bip_C_Hips
  const spine = bones.J_Bip_C_Spine
  const lLeg = bones.J_Bip_L_UpperLeg
  const rLeg = bones.J_Bip_R_UpperLeg

  const hipsRestWorldQuat = new THREE.Quaternion()
  const restBasisQuat = new THREE.Quaternion()

  if (hips) hips.getWorldQuaternion(hipsRestWorldQuat)

  if (hips && spine && lLeg && rLeg) {
    hips.getWorldPosition(tmpV0)
    spine.getWorldPosition(tmpV1)
    lLeg.getWorldPosition(tmpV2)
    rLeg.getWorldPosition(tmpV3)

    const restUp = tmpV4.copy(tmpV1).sub(tmpV0)
    if (restUp.lengthSq() > EPS) restUp.normalize()

    const restRight = tmpV5.copy(tmpV3).sub(tmpV2)
    if (restRight.lengthSq() > EPS) restRight.normalize()

    const restForward = tmpV6.copy(restRight).cross(restUp)
    if (restForward.lengthSq() > EPS) restForward.normalize()

    restRight.copy(restUp).cross(restForward)
    if (restRight.lengthSq() > EPS) restRight.normalize()

    tmpM0.makeBasis(restRight, restUp, restForward)
    restBasisQuat.setFromRotationMatrix(tmpM0)
  }

  const armRest = { L: { upperPlaneNormalLocal: null }, R: { upperPlaneNormalLocal: null } }

  function computeUpperPlaneNormalLocal(upper, lower, hand) {
    const p0 = new THREE.Vector3()
    const p1 = new THREE.Vector3()
    const p2 = new THREE.Vector3()
    const d0 = new THREE.Vector3()
    const d1 = new THREE.Vector3()
    const n = new THREE.Vector3()
    const q = new THREE.Quaternion()

    upper.getWorldPosition(p0)
    lower.getWorldPosition(p1)
    hand.getWorldPosition(p2)

    d0.copy(p1).sub(p0)
    d1.copy(p2).sub(p1)

    if (d0.lengthSq() < EPS || d1.lengthSq() < EPS) return null

    d0.normalize()
    d1.normalize()

    n.copy(d0).cross(d1)
    if (n.lengthSq() < EPS) return null

    n.normalize()

    upper.getWorldQuaternion(q)
    q.invert()

    n.applyQuaternion(q)
    return n
  }

  const lUpper = bones.J_Bip_L_UpperArm
  const lLower = bones.J_Bip_L_LowerArm
  const lHand = bones.J_Bip_L_Hand

  if (lUpper && lLower && lHand) {
    armRest.L.upperPlaneNormalLocal = computeUpperPlaneNormalLocal(lUpper, lLower, lHand)
  }

  const rUpper = bones.J_Bip_R_UpperArm
  const rLower = bones.J_Bip_R_LowerArm
  const rHand = bones.J_Bip_R_Hand

  if (rUpper && rLower && rHand) {
    armRest.R.upperPlaneNormalLocal = computeUpperPlaneNormalLocal(rUpper, rLower, rHand)
  }

  return {
    bones,
    rest,
    missing,
    hipsRestWorldQuat,
    restBasisQuat,
    armRest,
  }
}

function resetRigPose(rigObj) {
  for (const [name, rest] of Object.entries(rigObj.rest)) {
    const bone = rigObj.bones[name]
    if (!bone) continue
    bone.quaternion.copy(rest.q)
    bone.position.copy(rest.p)
  }
}

function applyHipsFromPose(rigObj, positions) {
  const hips = rigObj.bones.J_Bip_C_Hips
  if (!hips) return

  if (rigObj.restBasisQuat.lengthSq() < EPS) return

  readLandmark(positions, MP.LEFT_HIP, tmpV0)
  readLandmark(positions, MP.RIGHT_HIP, tmpV1)
  readLandmark(positions, MP.LEFT_SHOULDER, tmpV2)
  readLandmark(positions, MP.RIGHT_SHOULDER, tmpV3)

  const hipCenter = tmpV4.copy(tmpV0).add(tmpV1).multiplyScalar(0.5)
  const shoulderCenter = tmpV5.copy(tmpV2).add(tmpV3).multiplyScalar(0.5)

  const targetUp = tmpV6.copy(shoulderCenter).sub(hipCenter)
  if (targetUp.lengthSq() < EPS) return
  targetUp.normalize()

  const targetRight = tmpV2.copy(tmpV1).sub(tmpV0)
  if (targetRight.lengthSq() < EPS) return
  targetRight.normalize()

  const targetForward = tmpV3.copy(targetRight).cross(targetUp)
  if (targetForward.lengthSq() < EPS) return
  targetForward.normalize()

  targetRight.copy(targetUp).cross(targetForward)
  if (targetRight.lengthSq() < EPS) return
  targetRight.normalize()

  tmpM0.makeBasis(targetRight, targetUp, targetForward)
  tmpQ0.setFromRotationMatrix(tmpM0)

  tmpQ1.copy(rigObj.restBasisQuat).invert()
  tmpQ2.copy(tmpQ0).multiply(tmpQ1)

  tmpQ3.copy(tmpQ2).multiply(rigObj.hipsRestWorldQuat)
  setBoneWorldQuaternion(hips, tmpQ3)
}

function rotateBoneToLandmarks(rigObj, boneName, childName, positions, fromIndex, toIndex, weight = 1) {
  const bone = rigObj.bones[boneName]
  const child = rigObj.bones[childName]
  if (!bone || !child) return

  if (!unitDirectionFromLandmarks(positions, fromIndex, toIndex, tmpV6)) return
  rotateBoneTowardDirection(bone, child, tmpV6, weight)
}

function applyHand(rigObj, side) {
  const isLeft = side === 'L'
  const prefix = isLeft ? 'J_Bip_L_' : 'J_Bip_R_'
  const base = isLeft ? LH : RH

  rotateBoneToLandmarks(rigObj, `${prefix}Hand`, `${prefix}Middle1`, landmarkPositions, base + 0, base + 9, 1)

  rotateBoneToLandmarks(rigObj, `${prefix}Thumb1`, `${prefix}Thumb2`, landmarkPositions, base + 1, base + 2, 1)
  rotateBoneToLandmarks(rigObj, `${prefix}Thumb2`, `${prefix}Thumb3`, landmarkPositions, base + 2, base + 3, 1)

  rotateBoneToLandmarks(rigObj, `${prefix}Index1`, `${prefix}Index2`, landmarkPositions, base + 5, base + 6, 1)
  rotateBoneToLandmarks(rigObj, `${prefix}Index2`, `${prefix}Index3`, landmarkPositions, base + 6, base + 7, 1)

  rotateBoneToLandmarks(rigObj, `${prefix}Middle1`, `${prefix}Middle2`, landmarkPositions, base + 9, base + 10, 1)
  rotateBoneToLandmarks(rigObj, `${prefix}Middle2`, `${prefix}Middle3`, landmarkPositions, base + 10, base + 11, 1)

  rotateBoneToLandmarks(rigObj, `${prefix}Ring1`, `${prefix}Ring2`, landmarkPositions, base + 13, base + 14, 1)
  rotateBoneToLandmarks(rigObj, `${prefix}Ring2`, `${prefix}Ring3`, landmarkPositions, base + 14, base + 15, 1)

  rotateBoneToLandmarks(rigObj, `${prefix}Little1`, `${prefix}Little2`, landmarkPositions, base + 17, base + 18, 1)
  rotateBoneToLandmarks(rigObj, `${prefix}Little2`, `${prefix}Little3`, landmarkPositions, base + 18, base + 19, 1)
}

function clampNumber(v, min, max) {
  if (v < min) return min
  if (v > max) return max
  return v
}

function applyArmIK(rigObj, side) {
  const isLeft = side === 'L'

  const upper = rigObj.bones[isLeft ? 'J_Bip_L_UpperArm' : 'J_Bip_R_UpperArm']
  const lower = rigObj.bones[isLeft ? 'J_Bip_L_LowerArm' : 'J_Bip_R_LowerArm']
  const hand = rigObj.bones[isLeft ? 'J_Bip_L_Hand' : 'J_Bip_R_Hand']
  if (!upper || !lower || !hand) return

  const wristIndex = isLeft ? MP.LEFT_WRIST : MP.RIGHT_WRIST
  const elbowIndex = isLeft ? MP.LEFT_ELBOW : MP.RIGHT_ELBOW
  const restNormalLocal = isLeft ? rigObj.armRest?.L?.upperPlaneNormalLocal : rigObj.armRest?.R?.upperPlaneNormalLocal

  upper.getWorldPosition(tmpV0)
  lower.getWorldPosition(tmpV1)
  hand.getWorldPosition(tmpV2)

  const L1 = tmpV0.distanceTo(tmpV1)
  const L2 = tmpV1.distanceTo(tmpV2)
  if (L1 < EPS || L2 < EPS) return

  readLandmark(landmarkPositions, wristIndex, tmpV3)
  readLandmark(landmarkPositions, elbowIndex, tmpV4)

  tmpV5.copy(tmpV3).sub(tmpV0)
  const d0 = tmpV5.length()
  if (d0 < EPS) return

  const dir = tmpV5.multiplyScalar(1 / d0)

  tmpV6.copy(tmpV4).sub(tmpV0)
  const proj = tmpV6.dot(dir)
  tmpV6.addScaledVector(dir, -proj)

  if (tmpV6.lengthSq() < EPS) {
    tmpV6.set(0, 1, 0).cross(dir)
    if (tmpV6.lengthSq() < EPS) tmpV6.set(1, 0, 0).cross(dir)
  }

  tmpV6.normalize()

  const minD = Math.abs(L1 - L2) + 1e-4
  const maxD = L1 + L2 - 1e-4
  const d = maxD > minD ? clampNumber(d0, minD, maxD) : d0

  const cos0 = clampNumber((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1)
  const angle0 = Math.acos(cos0)

  const along = Math.cos(angle0) * L1
  const height = Math.sin(angle0) * L1

  tmpV1.copy(dir).multiplyScalar(along).add(tmpV0)

  tmpV2.copy(tmpV1).addScaledVector(tmpV6, height)
  tmpV5.copy(tmpV1).addScaledVector(tmpV6, -height)

  if (tmpV2.distanceToSquared(tmpV4) > tmpV5.distanceToSquared(tmpV4)) {
    tmpV2.copy(tmpV5)
  }

  tmpV6.copy(tmpV2).sub(tmpV0)
  if (tmpV6.lengthSq() < EPS) return
  tmpV6.normalize()

  let hasPlaneTarget = false
  if (restNormalLocal) {
    tmpV1.copy(tmpV3).sub(tmpV2)
    if (tmpV1.lengthSq() > EPS) {
      tmpV1.normalize()
      tmpV5.copy(tmpV6).cross(tmpV1)
      if (tmpV5.lengthSq() > EPS) {
        tmpV5.normalize()
        hasPlaneTarget = true
      }
    }
  }

  rotateBoneTowardDirection(upper, lower, tmpV6, 1)

  if (hasPlaneTarget) {
    upper.getWorldQuaternion(tmpQ0)
    tmpV4.copy(restNormalLocal).applyQuaternion(tmpQ0)
    tmpV4.addScaledVector(tmpV6, -tmpV4.dot(tmpV6))

    tmpV1.copy(tmpV5).addScaledVector(tmpV6, -tmpV5.dot(tmpV6))

    if (tmpV4.lengthSq() > EPS && tmpV1.lengthSq() > EPS) {
      tmpV4.normalize()
      tmpV1.normalize()

      tmpV2.copy(tmpV4).cross(tmpV1)
      const sin = tmpV6.dot(tmpV2)
      const cos = tmpV4.dot(tmpV1)
      const angle = Math.atan2(sin, cos)

      if (Number.isFinite(angle) && Math.abs(angle) > 1e-5) {
        tmpQ1.setFromAxisAngle(tmpV6, angle * ARM_TWIST_WEIGHT)

        upper.getWorldQuaternion(tmpQ2)
        tmpQ2.premultiply(tmpQ1)
        setBoneWorldQuaternion(upper, tmpQ2)
      }
    }
  }

  lower.getWorldPosition(tmpV1)
  tmpV5.copy(tmpV3).sub(tmpV1)
  if (tmpV5.lengthSq() > EPS) {
    tmpV5.normalize()
    rotateBoneTowardDirection(lower, hand, tmpV5, 1)
  }
}

function applyRigPose(rigObj) {
  if (!rigObj) return

  resetRigPose(rigObj)

  applyHipsFromPose(rigObj, landmarkPositions)

  rotateBoneToLandmarks(rigObj, 'J_Bip_L_UpperLeg', 'J_Bip_L_LowerLeg', landmarkPositions, MP.LEFT_HIP, MP.LEFT_KNEE, 1)
  rotateBoneToLandmarks(
    rigObj,
    'J_Bip_L_LowerLeg',
    'J_Bip_L_Foot',
    landmarkPositions,
    MP.LEFT_KNEE,
    MP.LEFT_ANKLE,
    1,
  )
  rotateBoneToLandmarks(rigObj, 'J_Bip_L_Foot', 'J_Bip_L_ToeBase', landmarkPositions, MP.LEFT_ANKLE, MP.LEFT_FOOT_INDEX, 1)

  rotateBoneToLandmarks(rigObj, 'J_Bip_R_UpperLeg', 'J_Bip_R_LowerLeg', landmarkPositions, MP.RIGHT_HIP, MP.RIGHT_KNEE, 1)
  rotateBoneToLandmarks(
    rigObj,
    'J_Bip_R_LowerLeg',
    'J_Bip_R_Foot',
    landmarkPositions,
    MP.RIGHT_KNEE,
    MP.RIGHT_ANKLE,
    1,
  )
  rotateBoneToLandmarks(rigObj, 'J_Bip_R_Foot', 'J_Bip_R_ToeBase', landmarkPositions, MP.RIGHT_ANKLE, MP.RIGHT_FOOT_INDEX, 1)

  rotateBoneToLandmarks(rigObj, 'J_Bip_L_Shoulder', 'J_Bip_L_UpperArm', landmarkPositions, MP.LEFT_SHOULDER, MP.LEFT_ELBOW, 0.35)
  applyArmIK(rigObj, 'L')

  rotateBoneToLandmarks(rigObj, 'J_Bip_R_Shoulder', 'J_Bip_R_UpperArm', landmarkPositions, MP.RIGHT_SHOULDER, MP.RIGHT_ELBOW, 0.35)
  applyArmIK(rigObj, 'R')

  readLandmark(landmarkPositions, MP.LEFT_SHOULDER, tmpV0)
  readLandmark(landmarkPositions, MP.RIGHT_SHOULDER, tmpV1)
  const shoulderCenter = tmpV2.copy(tmpV0).add(tmpV1).multiplyScalar(0.5)

  readLandmark(landmarkPositions, MP.NOSE, tmpV3)

  tmpV4.copy(tmpV3).sub(shoulderCenter)
  if (tmpV4.lengthSq() > EPS) {
    tmpV4.normalize()

    const neck = rigObj.bones.J_Bip_C_Neck
    const head = rigObj.bones.J_Bip_C_Head
    if (neck && head) {
      rotateBoneTowardDirection(neck, head, tmpV4, 0.6)
    }
  }

  applyHand(rigObj, 'L')
  applyHand(rigObj, 'R')
}

function getFrame(i) {
  const seq = sequence.value
  if (!seq) return null

  const [frames, cols] = seq.shape
  if (!Number.isFinite(frames) || !Number.isFinite(cols)) return null

  const idx = clampFrameIndex(i)
  const start = idx * cols
  const end = start + cols

  return seq.data.subarray(start, end)
}

function applyFrame(i) {
  const frame = getFrame(i)
  if (!frame || !pointsGeometry || !lineGeometry) return

  const addX = centerXY.value ? -0.5 : 0
  const mulY = flipY.value ? -1 : 1
  const addY = centerXY.value ? (flipY.value ? 0.5 : -0.5) : 0
  const mulZ = invertZ.value ? -1 : 1

  fillLandmarkPositions(landmarkPositions, frame, {
    scaleXY: scaleXY.value,
    scaleZ: scaleZ.value,
    transform: { mulX: 1, addX, mulY, addY, mulZ, addZ: 0 },
  })

  if (anchorHandsToWrists.value) {
    anchorHandToPoseWrist(landmarkPositions, MP.LEFT_WRIST, LH)
    anchorHandToPoseWrist(landmarkPositions, MP.RIGHT_WRIST, RH)
  }

  fillLineSegmentsPositions(linePositions, landmarkPositions, CONNECTIONS)

  pointsGeometry.attributes.position.needsUpdate = true
  lineGeometry.attributes.position.needsUpdate = true

  if (rig && modelRoot) {
    applyRigPose(rig)

    if (followHips.value) {
      const hipsBone = rig.bones.J_Bip_C_Hips
      if (hipsBone) {
        readLandmark(landmarkPositions, MP.LEFT_HIP, tmpV0)
        readLandmark(landmarkPositions, MP.RIGHT_HIP, tmpV1)

        tmpV2.copy(tmpV0).add(tmpV1).multiplyScalar(0.5)
        tmpV2.x += rootOffsetX.value
        tmpV2.y += rootOffsetY.value
        tmpV2.z += rootOffsetZ.value

        hipsBone.getWorldPosition(tmpV3)
        modelRoot.position.add(tmpV2.sub(tmpV3))
      }
    }

    modelRoot.updateMatrixWorld(true)
  }
}

function updateVisibility() {
  if (points) points.visible = showPoints.value
  if (lines) lines.visible = showSkeleton.value
  if (modelRoot) modelRoot.visible = showModel.value
}

function updateModelScale() {
  if (!modelRoot) return
  modelRoot.scale.setScalar(modelScale.value)
}

async function loadSequenceFromArrayBuffer(buffer, label) {
  try {
    const parsed = parseNpy(buffer)

    if (parsed.fortranOrder) {
      throw new Error('NPY: fortran_order=True 는 지원하지 않습니다.')
    }

    if (!Array.isArray(parsed.shape) || parsed.shape.length !== 2) {
      throw new Error(`NPY: shape가 2D가 아닙니다. shape=${JSON.stringify(parsed.shape)}`)
    }

    const [frames, cols] = parsed.shape
    if (cols !== 258) {
      throw new Error(`NPY: (T, 258) 형태를 기대했는데 cols=${cols} 입니다.`)
    }

    sequence.value = parsed
    frameIndex.value = 0
    applyFrame(0)

    setSeqStatus(`${label}: 로드 완료 (frames=${frames}, cols=${cols}, dtype=${parsed.descr})`)
  } catch (err) {
    setSeqStatus(`${label}: 로드 실패: ${err instanceof Error ? err.message : String(err)}`)
    console.error(err)
  }
}

async function loadDefaultSequence() {
  setSeqStatus('sequence_30x258.npy: 로딩 중...')

  const res = await fetch('/sequence_30x258.npy')
  if (!res.ok) {
    setSeqStatus('public/sequence_30x258.npy 를 찾을 수 없습니다. (파일 업로드로 로드 가능)')
    return
  }

  const buf = await res.arrayBuffer()
  await loadSequenceFromArrayBuffer(buf, 'sequence_30x258.npy')
}

async function loadSampleSequence() {
  setSeqStatus('sample_coherent_3d_120x258.npy: 로딩 중...')

  const res = await fetch('/sample_coherent_3d_120x258.npy')
  if (!res.ok) {
    setSeqStatus('public/sample_coherent_3d_120x258.npy 를 찾을 수 없습니다.')
    return
  }

  const buf = await res.arrayBuffer()
  await loadSequenceFromArrayBuffer(buf, 'sample_coherent_3d_120x258.npy')
}

async function onNpyFileChange(e) {
  const file = e.target.files?.[0]
  if (!file) return
  const buf = await file.arrayBuffer()
  await loadSequenceFromArrayBuffer(buf, file.name)
  e.target.value = ''
}

function clearModel() {
  if (modelRoot && scene) {
    scene.remove(modelRoot)

    modelRoot.traverse((obj) => {
      if (!obj.isMesh) return

      obj.geometry?.dispose?.()

      const mat = obj.material
      if (!mat) return
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose?.())
      else mat.dispose?.()
    })
  }

  rig = null
  modelRoot = null

  if (modelObjectUrl) {
    URL.revokeObjectURL(modelObjectUrl)
    modelObjectUrl = null
  }
}

async function loadModelFromUrl(url, label) {
  setModelStatus(`${label}: 모델 로딩 중...`)

  clearModel()

  try {
    const gltf = await gltfLoader.loadAsync(url)
    modelRoot = gltf.scene
    modelRoot.visible = showModel.value
    modelRoot.scale.setScalar(modelScale.value)

    modelRoot.traverse((obj) => {
      if (obj.isMesh && obj.material && !Array.isArray(obj.material)) {
        obj.material.side = THREE.DoubleSide
      }
    })

    rig = buildRig(modelRoot)

    scene.add(modelRoot)
    applyFrame(frameIndex.value)

    const found = Object.keys(rig.bones).length
    const missing = rig.missing.length

    setModelStatus(`${label}: 로드 완료 (bones: ${found}, missing: ${missing})`)
  } catch (err) {
    setModelStatus(`${label}: 로드 실패: ${err instanceof Error ? err.message : String(err)}`)
    console.error(err)
  }
}

async function loadDefaultModel() {
  const url = '/model.glb'

  try {
    const head = await fetch(url, { method: 'HEAD' })
    if (!head.ok) {
      setModelStatus('model.glb: 파일이 없습니다. (public/model.glb 에 넣거나 업로드로 로드하세요)')
      return
    }
  } catch {
  }

  await loadModelFromUrl(url, 'model.glb')
}

async function onModelFileChange(e) {
  const file = e.target.files?.[0]
  if (!file) return

  const url = URL.createObjectURL(file)
  modelObjectUrl = url

  await loadModelFromUrl(url, file.name)
  e.target.value = ''
}

function initThree() {
  const el = viewerEl.value
  if (!el) return

  scene = new THREE.Scene()
  scene.background = new THREE.Color('#0b0d10')

  camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100)
  camera.position.set(1.4, 0.8, 2.2)

  renderer = new THREE.WebGLRenderer({ antialias: true })
  renderer.setPixelRatio(window.devicePixelRatio || 1)
  renderer.outputColorSpace = THREE.SRGBColorSpace

  const canvas = renderer.domElement
  canvas.style.position = 'absolute'
  canvas.style.inset = '0'
  canvas.style.width = '100%'
  canvas.style.height = '100%'
  canvas.style.display = 'block'

  el.appendChild(canvas)

  const rectNow = el.getBoundingClientRect()
  lastResizeW = Math.max(1, Math.round(rectNow.width))
  lastResizeH = Math.max(1, Math.round(rectNow.height))
  renderer.setSize(lastResizeW, lastResizeH, false)
  camera.aspect = lastResizeW / lastResizeH
  camera.updateProjectionMatrix()

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.target.set(0, -0.4, 0)
  controls.update()

  const ambient = new THREE.AmbientLight(0xffffff, 0.65)
  scene.add(ambient)

  const dir = new THREE.DirectionalLight(0xffffff, 0.9)
  dir.position.set(2, 2, 2)
  scene.add(dir)

  const grid = new THREE.GridHelper(4, 20, 0x334155, 0x1f2937)
  grid.position.y = -1
  scene.add(grid)

  const axes = new THREE.AxesHelper(0.5)
  scene.add(axes)

  pointsGeometry = new THREE.BufferGeometry()
  pointsGeometry.setAttribute('position', new THREE.BufferAttribute(landmarkPositions, 3))
  const pointsMat = new THREE.PointsMaterial({ size: 0.02, color: 0xff5c8a })
  points = new THREE.Points(pointsGeometry, pointsMat)
  points.visible = showPoints.value
  scene.add(points)

  lineGeometry = new THREE.BufferGeometry()
  lineGeometry.setAttribute('position', new THREE.BufferAttribute(linePositions, 3))
  const lineMat = new THREE.LineBasicMaterial({ color: 0x4ade80 })
  lines = new THREE.LineSegments(lineGeometry, lineMat)
  lines.visible = showSkeleton.value
  scene.add(lines)

  resizeObserver = new ResizeObserver((entries) => {
    const rect = entries[0]?.contentRect
    if (!rect) return

    const w = Math.max(1, Math.round(rect.width))
    const h = Math.max(1, Math.round(rect.height))

    if (w === lastResizeW && h === lastResizeH) return
    lastResizeW = w
    lastResizeH = h

    renderer.setSize(w, h, false)
    camera.aspect = w / h
    camera.updateProjectionMatrix()
  })
  resizeObserver.observe(el)

  updateVisibility()
}

function tick(ts) {
  rafId = requestAnimationFrame(tick)

  if (!renderer || !scene || !camera || !controls) return

  if (!lastTs) lastTs = ts
  const dt = Math.min(0.1, (ts - lastTs) / 1000)
  lastTs = ts

  controls.update()

  if (isPlaying.value && frameCount.value > 0) {
    accumulator += dt

    const step = 1 / Math.max(1, fps.value)
    if (accumulator >= step) {
      const steps = Math.floor(accumulator / step)
      accumulator -= steps * step
      frameIndex.value = (frameIndex.value + steps) % frameCount.value
    }
  }

  renderer.render(scene, camera)
}

function togglePlay() {
  isPlaying.value = !isPlaying.value
}

function stepFrame(delta) {
  isPlaying.value = false
  frameIndex.value = clampFrameIndex(frameIndex.value + delta)
}

onMounted(async () => {
  initThree()
  rafId = requestAnimationFrame(tick)

  await loadDefaultSequence()
  await loadDefaultModel()
})

onBeforeUnmount(() => {
  if (rafId) cancelAnimationFrame(rafId)

  resizeObserver?.disconnect?.()

  clearModel()

  pointsGeometry?.dispose?.()
  lineGeometry?.dispose?.()

  points?.material?.dispose?.()
  lines?.material?.dispose?.()

  controls?.dispose?.()

  if (renderer) {
    renderer.dispose?.()
    const canvas = renderer.domElement
    canvas?.parentNode?.removeChild(canvas)
  }

  renderer = null
  scene = null
  camera = null
  controls = null
})

watch([showPoints, showSkeleton, showModel], updateVisibility)
watch(modelScale, updateModelScale)
watch(
  [
    frameIndex,
    scaleXY,
    scaleZ,
    centerXY,
    flipY,
    invertZ,
    anchorHandsToWrists,
    followHips,
    rootOffsetX,
    rootOffsetY,
    rootOffsetZ,
  ],
  () => applyFrame(frameIndex.value),
  { flush: 'sync' },
)
</script>

<template>
  <div class="page">
    <div class="viewer" ref="viewerEl" />

    <aside class="panel">
      <h1 class="title">GLB + MediaPipe(.npy) Motion Viewer</h1>

      <div class="row">
        <button type="button" class="btn" @click="togglePlay">
          {{ isPlaying ? 'Pause' : 'Play' }}
        </button>
        <button type="button" class="btn" @click="stepFrame(-1)">Prev</button>
        <button type="button" class="btn" @click="stepFrame(1)">Next</button>
      </div>

      <div class="block">
        <div class="label">Frame: {{ frameCount ? frameIndex + 1 : 0 }} / {{ frameCount }}</div>
        <input
          v-model.number="frameIndex"
          class="range"
          type="range"
          min="0"
          :max="Math.max(0, frameCount - 1)"
          step="1"
        />
      </div>

      <div class="grid">
        <label class="field">
          <span>FPS</span>
          <input v-model.number="fps" type="number" min="1" max="60" step="1" />
        </label>

        <label class="field">
          <span>Scale XY</span>
          <input v-model.number="scaleXY" type="number" step="0.1" />
        </label>

        <label class="field">
          <span>Depth (Z)</span>
          <input v-model.number="scaleZ" type="number" step="0.1" />
        </label>

        <label class="field">
          <span>Model scale</span>
          <input v-model.number="modelScale" type="number" step="0.1" />
        </label>
      </div>

      <div class="block">
        <div class="label">Model root</div>
        <label class="check"><input v-model="followHips" type="checkbox" /> Follow hips</label>
        <div class="grid">
          <label class="field">
            <span>Root offset X</span>
            <input v-model.number="rootOffsetX" type="number" step="0.05" />
          </label>

          <label class="field">
            <span>Root offset Y</span>
            <input v-model.number="rootOffsetY" type="number" step="0.05" />
          </label>

          <label class="field">
            <span>Root offset Z</span>
            <input v-model.number="rootOffsetZ" type="number" step="0.05" />
          </label>
        </div>
      </div>

      <div class="block">
        <div class="label">Coordinate transform</div>
        <label class="check"><input v-model="centerXY" type="checkbox" /> Center XY</label>
        <label class="check"><input v-model="flipY" type="checkbox" /> Flip Y</label>
        <label class="check"><input v-model="invertZ" type="checkbox" /> Invert Z</label>
        <label class="check"><input v-model="anchorHandsToWrists" type="checkbox" /> Anchor hands to pose wrists</label>
      </div>

      <div class="block">
        <label class="check"><input v-model="showPoints" type="checkbox" /> Points</label>
        <label class="check"><input v-model="showSkeleton" type="checkbox" /> Skeleton lines</label>
        <label class="check"><input v-model="showModel" type="checkbox" /> GLB model</label>
      </div>

      <div class="block">
        <div class="label">Load .npy</div>
        <div class="row">
          <button type="button" class="btn" @click="loadDefaultSequence">public/sequence_30x258.npy</button>
          <button type="button" class="btn" @click="loadSampleSequence">sample 3D (coherent)</button>
          <input type="file" accept=".npy" @change="onNpyFileChange" />
        </div>
      </div>

      <div class="block">
        <div class="label">Load model</div>
        <div class="row">
          <button type="button" class="btn" @click="loadDefaultModel">public/model.glb</button>
          <input type="file" accept=".glb,.gltf" @change="onModelFileChange" />
        </div>
      </div>

      <div class="status">{{ statusText || ' ' }}</div>
    </aside>
  </div>
</template>

<style scoped>
.page {
  height: 100%;
  width: 100%;
  overflow: hidden;
  display: grid;
  grid-template-columns: 1fr 360px;
  background: #0b0d10;
  color: #e5e7eb;
}

.viewer {
  position: relative;
  overflow: hidden;
  min-width: 0;
  min-height: 0;
}

.panel {
  padding: 16px;
  border-left: 1px solid #1f2937;
  background: #0f172a;
  overflow: auto;
  min-width: 0;
  min-height: 0;
}

.title {
  margin: 0 0 12px;
  font-size: 16px;
  font-weight: 700;
}

.row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.block {
  margin-top: 12px;
}

.label {
  font-size: 12px;
  opacity: 0.9;
  margin-bottom: 6px;
}

.grid {
  margin-top: 12px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

.field {
  display: grid;
  gap: 6px;
  font-size: 12px;
}

.field input {
  width: 100%;
}

.range {
  width: 100%;
}

.btn {
  padding: 8px 10px;
  border: 1px solid #334155;
  border-radius: 10px;
  background: #111827;
  color: #e5e7eb;
  cursor: pointer;
}

.btn:hover {
  border-color: #60a5fa;
}

.check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-right: 10px;
  font-size: 12px;
}

.status {
  margin-top: 12px;
  padding: 10px;
  border-radius: 12px;
  border: 1px solid #1f2937;
  background: #0b1220;
  font-size: 12px;
  white-space: pre-wrap;
}
</style>
