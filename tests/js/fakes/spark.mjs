// A stand-in for Spark: SplatMesh "decodes" the bytes it is given. Bytes reading "BAD" fail to
// decode; bytes reading "HOLD" wait until the test calls __spark.release(). __spark.importFails
// makes the module itself fail to load (set before the first import in a fresh process).
export const spark = (globalThis.__spark ??= { meshes: [], held: [], release() {} });
spark.release = () => {
  for (const go of spark.held.splice(0)) go();
};
if (spark.importFails) throw new Error("network error loading spark.module.min.js");

export class SparkRenderer {
  dispose() {}
}

export class SplatMesh {
  constructor({ fileBytes, fileName }) {
    this.fileName = fileName;
    this.text = new TextDecoder().decode(fileBytes);
    this.disposed = false;
    spark.meshes.push(this);
    this.initialized = this.text.startsWith("BAD")
      ? Promise.reject(new Error(`not a splat: ${fileName}`))
      : this.text.startsWith("HOLD")
        ? new Promise((resolve) => spark.held.push(resolve))
        : Promise.resolve();
    this.initialized.catch(() => {});
  }
  dispose() {
    this.disposed = true;
  }
}
