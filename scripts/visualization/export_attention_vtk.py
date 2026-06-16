import os
import argparse
import numpy as np

try:
    import vtk
except ImportError as e:
    raise ImportError(
        "需要先安装 vtk：\n"
        "pip install vtk"
    ) from e


def load_payload(npy_path):
    data = np.load(npy_path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.shape == ():
        payload = data.item()
    elif isinstance(data, dict):
        payload = data
    else:
        try:
            payload = data.item()
        except Exception as e:
            raise ValueError(f"无法从 {npy_path} 读取 payload dict") from e

    if not isinstance(payload, dict):
        raise TypeError("读取到的 npy 内容不是 dict payload")
    return payload


def validate_payload(payload):
    required_keys = [
        "points_xyz_all_streamlines",
        "query_streamline_idx",
    ]
    for k in required_keys:
        if k not in payload:
            raise KeyError(f"payload 缺少字段: {k}")

    fibers = np.asarray(payload["points_xyz_all_streamlines"], dtype=np.float32)
    if fibers.ndim != 3 or fibers.shape[-1] != 3:
        raise ValueError(
            "points_xyz_all_streamlines 的形状必须是 [N, P, 3]"
        )

    query_idx = int(payload["query_streamline_idx"])
    n_streamlines = fibers.shape[0]
    if not (0 <= query_idx < n_streamlines):
        raise IndexError(
            f"query_streamline_idx={query_idx} 越界，N={n_streamlines}"
        )

    return fibers, query_idx


def get_full_attention_row(payload, n_streamlines, query_idx):
    """
    优先使用 attention_weights_full_row；
    如果没有，则使用 attention_target_indices_nonself + attention_weights_nonself 还原完整 attention row。
    """
    if "attention_weights_full_row" in payload:
        full_attn = np.asarray(payload["attention_weights_full_row"], dtype=np.float32).reshape(-1)
        if full_attn.shape[0] != n_streamlines:
            raise ValueError(
                f"attention_weights_full_row 长度不匹配: {full_attn.shape[0]} vs {n_streamlines}"
            )
        return full_attn

    if "attention_target_indices_nonself" in payload and "attention_weights_nonself" in payload:
        idx_nonself = np.asarray(payload["attention_target_indices_nonself"], dtype=np.int32).reshape(-1)
        w_nonself = np.asarray(payload["attention_weights_nonself"], dtype=np.float32).reshape(-1)

        if idx_nonself.shape[0] != w_nonself.shape[0]:
            raise ValueError("attention_target_indices_nonself 和 attention_weights_nonself 长度不一致")

        full_attn = np.zeros((n_streamlines,), dtype=np.float32)
        full_attn[idx_nonself] = w_nonself
        full_attn[query_idx] = 0.0
        return full_attn

    raise KeyError(
        "payload 里既没有 attention_weights_full_row，"
        "也没有 attention_target_indices_nonself + attention_weights_nonself"
    )


def get_top10_indices(payload, full_attn, query_idx, topk=10):
    """
    取 attention 最大的 top-k，排除 query 自己。
    若 payload 中已有 topk_indices，也会再次过滤 query，并按 full_attn 重新排序。
    """
    n_streamlines = full_attn.shape[0]

    if "topk_indices" in payload:
        topk_indices = np.asarray(payload["topk_indices"], dtype=np.int32).reshape(-1)
        topk_indices = topk_indices[(topk_indices >= 0) & (topk_indices < n_streamlines)]
        topk_indices = topk_indices[topk_indices != query_idx]
        topk_indices = np.unique(topk_indices)

        if topk_indices.shape[0] > 0:
            order = np.argsort(full_attn[topk_indices])[::-1]
            topk_indices = topk_indices[order]

        # 如果不够 topk，再从剩余里补齐
        if topk_indices.shape[0] < topk:
            all_idx = np.arange(n_streamlines, dtype=np.int32)
            mask = np.ones(n_streamlines, dtype=bool)
            mask[query_idx] = False
            mask[topk_indices] = False
            remain = all_idx[mask]
            remain = remain[np.argsort(full_attn[remain])[::-1]]
            need = topk - topk_indices.shape[0]
            topk_indices = np.concatenate([topk_indices, remain[:need]])

        return topk_indices[:topk]

    all_idx = np.arange(n_streamlines, dtype=np.int32)
    nonself = all_idx[all_idx != query_idx]
    order = np.argsort(full_attn[nonself])[::-1]
    return nonself[order[:topk]]


def build_polydata_from_streamlines(streamlines, streamline_indices, attention_weights=None):
    """
    streamlines: [M, P, 3]
    streamline_indices: [M]
    attention_weights: [M] or None
    """
    streamlines = np.asarray(streamlines, dtype=np.float32)
    streamline_indices = np.asarray(streamline_indices, dtype=np.int32)

    if attention_weights is None:
        attention_weights = np.zeros((streamlines.shape[0],), dtype=np.float32)
    else:
        attention_weights = np.asarray(attention_weights, dtype=np.float32)

    if streamlines.shape[0] != streamline_indices.shape[0]:
        raise ValueError("streamlines 数量与 streamline_indices 数量不一致")

    if streamlines.shape[0] != attention_weights.shape[0]:
        raise ValueError("streamlines 数量与 attention_weights 数量不一致")

    points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()

    cell_streamline_idx = vtk.vtkIntArray()
    cell_streamline_idx.SetName("streamline_index")

    cell_attn = vtk.vtkFloatArray()
    cell_attn.SetName("attention_weight")

    point_offset = 0
    n_streamlines, n_points, _ = streamlines.shape

    for i in range(n_streamlines):
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(n_points)

        for j in range(n_points):
            x, y, z = streamlines[i, j]
            points.InsertNextPoint(float(x), float(y), float(z))
            line.GetPointIds().SetId(j, point_offset)
            point_offset += 1

        lines.InsertNextCell(line)
        cell_streamline_idx.InsertNextValue(int(streamline_indices[i]))
        cell_attn.InsertNextValue(float(attention_weights[i]))

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetLines(lines)
    polydata.GetCellData().AddArray(cell_streamline_idx)
    polydata.GetCellData().AddArray(cell_attn)

    return polydata


def write_vtk(polydata, out_path):
    writer = vtk.vtkPolyDataWriter()   # 写 legacy .vtk
    writer.SetFileName(out_path)
    writer.SetInputData(polydata)
    writer.SetFileTypeToBinary()
    ok = writer.Write()
    if ok != 1:
        raise IOError(f"写入失败: {out_path}")


def export_three_vtks(npy_path, out_dir, topk=10):
    os.makedirs(out_dir, exist_ok=True)

    payload = load_payload(npy_path)
    fibers, query_idx = validate_payload(payload)
    n_streamlines = fibers.shape[0]

    full_attn = get_full_attention_row(payload, n_streamlines, query_idx)
    top10_idx = get_top10_indices(payload, full_attn, query_idx, topk=topk)

    selected_mask = np.zeros(n_streamlines, dtype=bool)
    selected_mask[query_idx] = True
    selected_mask[top10_idx] = True
    other_idx = np.where(~selected_mask)[0].astype(np.int32)

    # 1) query streamline
    query_streamlines = fibers[[query_idx]]
    query_poly = build_polydata_from_streamlines(
        streamlines=query_streamlines,
        streamline_indices=np.array([query_idx], dtype=np.int32),
        attention_weights=np.array([full_attn[query_idx]], dtype=np.float32),
    )
    query_vtk_path = os.path.join(out_dir, "query_streamline.vtk")
    write_vtk(query_poly, query_vtk_path)

    # 2) top-10 streamlines
    top10_streamlines = fibers[top10_idx]
    top10_poly = build_polydata_from_streamlines(
        streamlines=top10_streamlines,
        streamline_indices=top10_idx,
        attention_weights=full_attn[top10_idx],
    )
    top10_vtk_path = os.path.join(out_dir, "top10_streamlines.vtk")
    write_vtk(top10_poly, top10_vtk_path)

    # 3) all other streamlines
    other_streamlines = fibers[other_idx]
    other_poly = build_polydata_from_streamlines(
        streamlines=other_streamlines,
        streamline_indices=other_idx,
        attention_weights=full_attn[other_idx],
    )
    other_vtk_path = os.path.join(out_dir, "other_streamlines.vtk")
    write_vtk(other_poly, other_vtk_path)

    print(f"[OK] 输入文件: {npy_path}")
    print(f"[OK] 总 streamline 数量: {n_streamlines}")
    print(f"[OK] query idx: {query_idx}")
    print(f"[OK] top-{topk} idx: {top10_idx.tolist()}")
    print(f"[OK] 其他 streamline 数量: {len(other_idx)}")
    print(f"[SAVE] {query_vtk_path}")
    print(f"[SAVE] {top10_vtk_path}")
    print(f"[SAVE] {other_vtk_path}")


def main():
    parser = argparse.ArgumentParser(
        description="读取 attention_payload.npy，并导出 query / top10 / others 三个 VTK"
    )
    parser.add_argument(
        "--npy",
        type=str,
        required=True,
        help="attention_payload.npy 路径"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="输出目录"
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="top-k attention streamlines，默认 10"
    )
    args = parser.parse_args()

    export_three_vtks(
        npy_path=args.npy,
        out_dir=args.out_dir,
        topk=args.topk,
    )


if __name__ == "__main__":
    main()