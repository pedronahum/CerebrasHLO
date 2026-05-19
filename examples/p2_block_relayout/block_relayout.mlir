// CerebrasHLO — a 2-D on-fabric relayout (DESIGN.md §17.3 — 2-D spatial
// stages, slice 1). X is a `[64,64]` tensor block-distributed `shard [4,4]`
// — a 16x16 block on each of the 16 PEs of a 4x4 tile. The `fabric.relayout`
// re-shards it to the unsharded `[]` layout: the 16 blocks are gathered onto
// PE(0,0) entirely over the fabric. The P*P PEs are chained in boustrophedon
// (snake) order — every hop a physical neighbour — and each PE forwards its
// accumulated blocks to the previous snake position. No host gather.
fabric.program dims [13, 13] {
  fabric.rect shape [4, 4] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 64], shard [4, 4]>
    %y = fabric.relayout %x
       : !fabric.dtensor<f32, [64, 64], shard [4, 4]>
      -> !fabric.dtensor<f32, [64, 64]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 64]>
    fabric.yield
  }
}
