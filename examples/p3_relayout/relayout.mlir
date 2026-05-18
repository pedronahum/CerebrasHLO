// CerebrasHLO — an on-fabric relayout (DESIGN.md §17.5 step 5). X is a
// `[64,16]` tensor row-sharded `shard [4,1]` — 16 rows on each of 4 PEs.
// The `fabric.relayout` re-shards it to the unsharded `[]` layout: the four
// slabs are gathered onto a single PE entirely over the fabric — each PE
// appends what it receives from the east after its own slab and forwards
// the lot west, so PE 0 ends with the whole tensor. No host gather; the
// re-shard is genuine fabric routing.
fabric.program dims [13, 3] {
  fabric.rect shape [4, 1] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    %y = fabric.relayout %x
       : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
      -> !fabric.dtensor<f32, [64, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 16]>
    fabric.yield
  }
}
