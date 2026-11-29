/// Pure-Rust minimal valid ONNX protobuf generator for integration tests and benchmarks.
/// Builds a real ONNX graph (`images: [B, 3, H, W]` -> `output0: [B, 6, 8]` YOLOv8 layout)
/// where anchor 0 emits class 0 confidence = mean red intensity and class 1 = mean blue intensity.
pub fn build_synthetic_detector_onnx(width: i64, height: i64) -> Vec<u8> {
    const CHANNELS: usize = 6;
    const ANCHORS: usize = 8;
    const FLAT: usize = CHANNELS * ANCHORS; // 48

    // W shape [3, 48] (row-major): channel c, anchor a sits at col = c * ANCHORS + a.
    // Anchor 0 gets class_0 = mean_R (c=4, a=0) and class_1 = mean_B (c=5, a=0).
    let mut w_data = vec![0.0_f32; 3 * FLAT];
    w_data[4 * ANCHORS] = 1.0; // row 0 (R) -> channel 4, anchor 0
    w_data[2 * FLAT + 5 * ANCHORS] = 1.0; // row 2 (B) -> channel 5, anchor 0

    // Bias shape [48]: anchor 0 box = (cx=0.5, cy=0.5, w=0.4, h=0.4) in normalized coords.
    let mut b_data = vec![0.0_f32; FLAT];
    b_data[0] = 0.5;
    b_data[ANCHORS] = 0.5;
    b_data[2 * ANCHORS] = 0.4;
    b_data[3 * ANCHORS] = 0.4;

    let reshape_dims: [i64; 3] = [-1, CHANNELS as i64, ANCHORS as i64];

    let init_w = pb_tensor_f32("W", &[3, FLAT as i64], &w_data);
    let init_b = pb_tensor_f32("B", &[FLAT as i64], &b_data);
    let init_shape = pb_tensor_i64("out_shape", &[3], &reshape_dims);

    let node_reduce = pb_node(
        &["images"],
        &["mean_hw"],
        "ReduceMean",
        &[pb_attr_ints("axes", &[2, 3]), pb_attr_int("keepdims", 0)],
    );
    let node_gemm = pb_node(&["mean_hw", "W", "B"], &["raw_flat"], "Gemm", &[]);
    let node_reshape = pb_node(&["raw_flat", "out_shape"], &["output0"], "Reshape", &[]);

    let input_vi = pb_value_info("images", 1, &[None, Some(3), Some(height), Some(width)]);
    let output_vi = pb_value_info(
        "output0",
        1,
        &[None, Some(CHANNELS as i64), Some(ANCHORS as i64)],
    );

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node_reduce);
    pb_bytes(&mut graph, 1, &node_gemm);
    pb_bytes(&mut graph, 1, &node_reshape);
    pb_str(&mut graph, 2, "synthetic_detector");
    pb_bytes(&mut graph, 5, &init_w);
    pb_bytes(&mut graph, 5, &init_b);
    pb_bytes(&mut graph, 5, &init_shape);
    pb_bytes(&mut graph, 11, &input_vi);
    pb_bytes(&mut graph, 12, &output_vi);

    let mut opset = Vec::new();
    pb_str(&mut opset, 1, "");
    pb_varint_field(&mut opset, 2, 13);

    let mut meta_names = Vec::new();
    pb_str(&mut meta_names, 1, "names");
    pb_str(&mut meta_names, 2, "{0: 'red_target', 1: 'blue_target'}");

    let mut model = Vec::new();
    pb_varint_field(&mut model, 1, 7);
    pb_str(&mut model, 2, "autocrop_test");
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    pb_bytes(&mut model, 14, &meta_names);
    model
}

fn pb_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn pb_tag(buf: &mut Vec<u8>, field: u32, wire_type: u32) {
    pb_varint(buf, ((field << 3) | wire_type) as u64);
}

fn pb_varint_field(buf: &mut Vec<u8>, field: u32, val: i64) {
    pb_tag(buf, field, 0);
    pb_varint(buf, val as u64);
}

fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(buf, field, 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(buf, field, s.as_bytes());
}

fn pb_node(inputs: &[&str], outputs: &[&str], op_type: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for inp in inputs {
        pb_str(&mut n, 1, inp);
    }
    for out in outputs {
        pb_str(&mut n, 2, out);
    }
    pb_str(&mut n, 4, op_type);
    for a in attrs {
        pb_bytes(&mut n, 5, a);
    }
    n
}

fn pb_attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_varint_field(&mut a, 3, val);
    pb_varint_field(&mut a, 20, 2);
    a
}

fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    for &v in vals {
        pb_varint_field(&mut a, 8, v);
    }
    pb_varint_field(&mut a, 20, 7);
    a
}

fn pb_tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_varint_field(&mut t, 1, d);
    }
    pb_varint_field(&mut t, 2, 1);
    pb_str(&mut t, 8, name);
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_bytes(&mut t, 9, &raw);
    t
}

fn pb_tensor_i64(name: &str, dims: &[i64], data: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_varint_field(&mut t, 1, d);
    }
    pb_varint_field(&mut t, 2, 7);
    pb_str(&mut t, 8, name);
    let mut raw = Vec::with_capacity(data.len() * 8);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_bytes(&mut t, 9, &raw);
    t
}

fn pb_value_info(name: &str, elem_type: i64, dims: &[Option<i64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for (idx, d) in dims.iter().enumerate() {
        let mut dim = Vec::new();
        match d {
            Some(v) => pb_varint_field(&mut dim, 1, *v),
            None => pb_str(&mut dim, 2, &format!("dim_{idx}")),
        }
        pb_bytes(&mut shape, 1, &dim);
    }

    let mut tensor_type = Vec::new();
    pb_varint_field(&mut tensor_type, 1, elem_type);
    pb_bytes(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &type_proto);
    vi
}
