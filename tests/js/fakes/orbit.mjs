import { Vector3 } from "three";

export class OrbitControls {
  constructor(camera) {
    this.camera = camera;
    this.target = new Vector3();
  }
  update() {}
  dispose() {}
}
