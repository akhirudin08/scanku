use base64::{engine::general_purpose::STANDARD as B64, Engine};
use image::{codecs::jpeg::JpegEncoder, imageops, Rgb, RgbImage};

fn decode(s: &str) -> Result<RgbImage, String> {
    let raw = s.split(',').last().unwrap_or(s);
    let bytes = B64.decode(raw).map_err(|e| e.to_string())?;
    Ok(image::load_from_memory(&bytes).map_err(|e| e.to_string())?.to_rgb8())
}

fn jpeg(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, 85).encode_image(img).map_err(|e| e.to_string())?;
    Ok(out)
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 { (a.0 - b.0).hypot(a.1 - b.1) }

/// Luruskan perspektif. Urutan sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah.
fn warp(src: &RgbImage, c: &[(f32, f32)]) -> RgbImage {
    let (sw, sh) = (src.width() as f32 - 1.0, src.height() as f32 - 1.0);
    let p: Vec<(f32, f32)> = c.iter().map(|q| (q.0 * sw, q.1 * sh)).collect();
    let w = dist(p[0], p[1]).max(dist(p[3], p[2])).round().max(2.0) as u32;
    let h = dist(p[0], p[3]).max(dist(p[1], p[2])).round().max(2.0) as u32;
    let (x0, y0, x1, y1, x2, y2, x3, y3) =
        (p[0].0, p[0].1, p[1].0, p[1].1, p[2].0, p[2].1, p[3].0, p[3].1);
    let (dx1, dx2, dx3) = (x1 - x2, x3 - x2, x0 - x1 + x2 - x3);
    let (dy1, dy2, dy3) = (y1 - y2, y3 - y2, y0 - y1 + y2 - y3);
    let den = dx1 * dy2 - dx2 * dy1;
    let den = if den.abs() < 1e-6 { 1e-6 } else { den };
    let g = (dx3 * dy2 - dx2 * dy3) / den;
    let k = (dx1 * dy3 - dx3 * dy1) / den;
    let (a, b) = (x1 - x0 + g * x1, x3 - x0 + k * x3);
    let (d, e) = (y1 - y0 + g * y1, y3 - y0 + k * y3);

    RgbImage::from_fn(w, h, |x, y| {
        let u = x as f32 / (w - 1) as f32;
        let v = y as f32 / (h - 1) as f32;
        let z = g * u + k * v + 1.0;
        let sx = ((a * u + b * v + x0) / z).clamp(0.0, sw);
        let sy = ((d * u + e * v + y0) / z).clamp(0.0, sh);
        let (ix, iy) = (sx as u32, sy as u32);
        let (jx, jy) = ((ix + 1).min(sw as u32), (iy + 1).min(sh as u32));
        let (fx, fy) = (sx - ix as f32, sy - iy as f32);
        let mut out = [0u8; 3];
        for i in 0..3 {
            let px = |x, y| src.get_pixel(x, y)[i] as f32;
            let top = px(ix, iy) * (1.0 - fx) + px(jx, iy) * fx;
            let bot = px(ix, jy) * (1.0 - fx) + px(jx, jy) * fx;
            out[i] = (top * (1.0 - fy) + bot * fy).round() as u8;
        }
        Rgb(out)
    })
}

fn luma(p: &Rgb<u8>) -> u32 { (p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000 }

/// Hitam putih dengan ambang adaptif, supaya bayangan tidak jadi blok hitam.
fn bw(img: &mut RgbImage) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut sum = vec![0u64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0u64;
        for x in 0..w {
            row += luma(img.get_pixel(x as u32, y as u32)) as u64;
            sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + row;
        }
    }
    let r = (w.max(h) / 40).max(8);
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (x.saturating_sub(r), y.saturating_sub(r));
            let (c, d) = ((x + r + 1).min(w), (y + r + 1).min(h));
            let s = sum[d * (w + 1) + c] + sum[b * (w + 1) + a]
                - sum[b * (w + 1) + c] - sum[d * (w + 1) + a];
            let mean = s / ((c - a) * (d - b)) as u64;
            let px = img.get_pixel_mut(x as u32, y as u32);
            let v = if (luma(px) as u64) * 100 < mean * 88 { 0 } else { 255 };
            *px = Rgb([v, v, v]);
        }
    }
}

#[tauri::command]
async fn process(data: String, corners: Vec<(f32, f32)>, rotate: u32, filter: String) -> Result<String, String> {
    if corners.len() != 4 { return Err("Butuh 4 sudut".into()); }
    let mut img = warp(&decode(&data)?, &corners);
    match filter.as_str() {
        "terang" => img.pixels_mut().for_each(|p| {
            for v in p.0.iter_mut() { *v = ((*v as f32 - 128.0) * 1.35 + 150.0).clamp(0.0, 255.0) as u8; }
        }),
        "abu" => img.pixels_mut().for_each(|p| { let v = luma(p) as u8; *p = Rgb([v, v, v]); }),
        "hp" => bw(&mut img),
        _ => {}
    }
    img = match rotate % 360 {
        90 => imageops::rotate90(&img),
        180 => imageops::rotate180(&img),
        270 => imageops::rotate270(&img),
        _ => img,
    };
    Ok(format!("data:image/jpeg;base64,{}", B64.encode(jpeg(&img)?)))
}

/// Susun PDF sederhana: satu JPEG per halaman, lebar A4.
#[tauri::command]
async fn make_pdf(pages: Vec<String>) -> Result<Vec<u8>, String> {
    let n = pages.len();
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut off = Vec::new();
    let mut obj = |pdf: &mut Vec<u8>, head: String, stream: Option<&[u8]>| {
        off.push(pdf.len());
        pdf.extend(format!("{} 0 obj\n{}\n", off.len(), head).bytes());
        if let Some(s) = stream {
            pdf.extend(b"stream\n");
            pdf.extend(s);
            pdf.extend(b"\nendstream\n");
        }
        pdf.extend(b"endobj\n");
    };
    let kids: String = (0..n).map(|i| format!("{} 0 R ", 3 + i * 3)).collect();
    obj(&mut pdf, "<</Type/Catalog/Pages 2 0 R>>".into(), None);
    obj(&mut pdf, format!("<</Type/Pages/Count {n}/Kids[{kids}]>>"), None);
    for (i, p) in pages.iter().enumerate() {
        let img = decode(p)?;
        let (w, h) = img.dimensions();
        let jpg = jpeg(&img)?;
        let ph = 595.0 * h as f32 / w as f32;
        let id = 3 + i * 3;
        obj(&mut pdf, format!("<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 {ph:.2}]/Resources<</XObject<</I {} 0 R>>>>/Contents {} 0 R>>", id + 2, id + 1), None);
        let c = format!("q 595 0 0 {ph:.2} 0 0 cm /I Do Q");
        obj(&mut pdf, format!("<</Length {}>>", c.len()), Some(c.as_bytes()));
        obj(&mut pdf, format!("<</Type/XObject/Subtype/Image/Width {w}/Height {h}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length {}>>", jpg.len()), Some(&jpg));
    }
    let xref = pdf.len();
    pdf.extend(format!("xref\n0 {}\n0000000000 65535 f \n", off.len() + 1).bytes());
    for o in &off { pdf.extend(format!("{o:010} 00000 n \n").bytes()); }
    pdf.extend(format!("trailer\n<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF", off.len() + 1).bytes());
    Ok(pdf)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![process, make_pdf])
        .run(tauri::generate_context!())
        .expect("gagal menjalankan aplikasi");
}
