use wasm_bindgen::prelude::*;
use cgmath::{Vector3, Point3, EuclideanSpace, InnerSpace};
use std::f32;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn log(s: &str);
}

macro_rules! console_log {
    ($($t:tt)*) => (log(&format_args!($($t)*).to_string()))
}

// Структуры для геометрии
#[derive(Clone, Copy)]
pub struct Ray {
    pub origin: Point3<f32>,
    pub direction: Vector3<f32>,
}

#[derive(Clone, Copy)]
pub struct Triangle {
    pub v0: Point3<f32>,
    pub v1: Point3<f32>,
    pub v2: Point3<f32>,
}

#[derive(Clone, Copy)]
pub struct HitResult {
    pub hit: bool,
    pub distance: f32,
    pub point: Point3<f32>,
    pub normal: Vector3<f32>,
    pub triangle_index: usize,
}

// BVH структура для ускорения
pub struct BVHNode {
    pub bounding_box: (Point3<f32>, Point3<f32>),
    pub left: Option<Box<BVHNode>>,
    pub right: Option<Box<BVHNode>>,
    pub triangles: Vec<usize>, // индексы треугольников в этом узле
}

pub struct BVH {
    pub root: Option<BVHNode>,
    pub triangles: Vec<Triangle>,
}

impl BVH {
    pub fn new(triangles: Vec<Triangle>) -> Self {
        let mut bvh = BVH {
            root: None,
            triangles,
        };
        bvh.build();
        bvh
    }

    fn build(&mut self) {
        if self.triangles.is_empty() {
            return;
        }

        let mut indices: Vec<usize> = (0..self.triangles.len()).collect();
        self.root = Some(self.build_node(&mut indices));
    }

    fn build_node(&self, indices: &mut [usize]) -> BVHNode {
        if indices.len() <= 4 { // листовой узел
            return BVHNode {
                bounding_box: self.calculate_bounding_box(indices),
                left: None,
                right: None,
                triangles: indices.to_vec(),
            };
        }

        // Находим ось с наибольшим разбросом
        let bbox = self.calculate_bounding_box(indices);
        let size = bbox.1 - bbox.0;
        let axis = if size.x > size.y && size.x > size.z {
            0 // x-axis
        } else if size.y > size.z {
            1 // y-axis
        } else {
            2 // z-axis
        };

        // Сортируем по выбранной оси
        indices.sort_by(|&a, &b| {
            let center_a = self.triangle_center(a);
            let center_b = self.triangle_center(b);
            center_a[axis].partial_cmp(&center_b[axis]).unwrap()
        });

        let mid = indices.len() / 2;
        let (left_indices, right_indices) = indices.split_at_mut(mid);

        BVHNode {
            bounding_box: bbox,
            left: Some(Box::new(self.build_node(left_indices))),
            right: Some(Box::new(self.build_node(right_indices))),
            triangles: Vec::new(),
        }
    }

    fn calculate_bounding_box(&self, indices: &[usize]) -> (Point3<f32>, Point3<f32>) {
        let mut min = Point3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut max = Point3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);

        for &idx in indices {
            let triangle = &self.triangles[idx];
            for vertex in &[triangle.v0, triangle.v1, triangle.v2] {
                min.x = min.x.min(vertex.x);
                min.y = min.y.min(vertex.y);
                min.z = min.z.min(vertex.z);
                max.x = max.x.max(vertex.x);
                max.y = max.y.max(vertex.y);
                max.z = max.z.max(vertex.z);
            }
        }

        (min, max)
    }

    fn triangle_center(&self, index: usize) -> Vector3<f32> {
        let triangle = &self.triangles[index];
        (triangle.v0.to_vec() + triangle.v1.to_vec() + triangle.v2.to_vec()) / 3.0
    }

    pub fn ray_intersect(&self, ray: &Ray) -> Option<HitResult> {
        self.root.as_ref().and_then(|root| self.ray_intersect_node(root, ray))
    }

    fn ray_intersect_node(&self, node: &BVHNode, ray: &Ray) -> Option<HitResult> {
        // Проверяем пересечение с bounding box
        if !self.ray_intersect_bbox(ray, &node.bounding_box) {
            return None;
        }

        // Если это листовой узел, проверяем пересечение с треугольниками
        if let (None, None) = (&node.left, &node.right) {
            return self.ray_intersect_triangles(ray, &node.triangles);
        }

        // Рекурсивно проверяем дочерние узлы
        let mut closest_hit = None;
        let mut closest_distance = f32::INFINITY;

        if let Some(ref left) = node.left {
            if let Some(hit) = self.ray_intersect_node(left, ray) {
                if hit.distance < closest_distance {
                    closest_distance = hit.distance;
                    closest_hit = Some(hit);
                }
            }
        }

        if let Some(ref right) = node.right {
            if let Some(hit) = self.ray_intersect_node(right, ray) {
                if hit.distance < closest_distance {
                    closest_hit = Some(hit);
                }
            }
        }

        closest_hit
    }

    fn ray_intersect_bbox(&self, ray: &Ray, bbox: &(Point3<f32>, Point3<f32>)) -> bool {
        let (min, max) = bbox;
        
        // Используем правильный алгоритм пересечения луча с AABB
        let mut tmin: f32 = 0.0;
        let mut tmax: f32 = f32::INFINITY;
        
        // Проверяем каждую ось
        for i in 0..3 {
            let ray_origin = [ray.origin.x, ray.origin.y, ray.origin.z][i];
            let ray_dir = [ray.direction.x, ray.direction.y, ray.direction.z][i];
            let bbox_min = [min.x, min.y, min.z][i];
            let bbox_max = [max.x, max.y, max.z][i];
            
            if ray_dir.abs() < 1e-6 {
                // Луч параллелен этой оси
                if ray_origin < bbox_min || ray_origin > bbox_max {
                    return false; // Луч не пересекает bbox
                }
            } else {
                let inv_dir = 1.0 / ray_dir;
                let mut t1 = (bbox_min - ray_origin) * inv_dir;
                let mut t2 = (bbox_max - ray_origin) * inv_dir;
                
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                
                if tmin > tmax {
                    return false; // Нет пересечения
                }
            }
        }
        
        let intersects = tmax >= 0.0 && tmin <= tmax;
        
        // Отладочная информация только для промахов
        if !intersects {
            console_log!("BBOX: ray origin({:.3}, {:.3}, {:.3}) dir({:.3}, {:.3}, {:.3}) bbox min({:.3}, {:.3}, {:.3}) max({:.3}, {:.3}, {:.3}) tmin={:.3} tmax={:.3} NO INTERSECT", 
                ray.origin.x, ray.origin.y, ray.origin.z,
                ray.direction.x, ray.direction.y, ray.direction.z,
                min.x, min.y, min.z, max.x, max.y, max.z, tmin, tmax);
        }

        intersects
    }

    fn ray_intersect_triangles(&self, ray: &Ray, triangle_indices: &[usize]) -> Option<HitResult> {
        let mut closest_hit = None;
        let mut closest_distance = f32::INFINITY;

        for &triangle_idx in triangle_indices {
            if let Some(hit) = self.ray_intersect_triangle(ray, triangle_idx) {
                if hit.distance < closest_distance && hit.distance > 0.001 {
                    closest_distance = hit.distance;
                    closest_hit = Some(hit);
                }
            }
        }

        closest_hit
    }

    fn ray_intersect_triangle(&self, ray: &Ray, triangle_idx: usize) -> Option<HitResult> {
        let triangle = &self.triangles[triangle_idx];
        
        // Алгоритм Möller-Trumbore
        let edge1 = triangle.v1 - triangle.v0;
        let edge2 = triangle.v2 - triangle.v0;
        let h = ray.direction.cross(edge2);
        let a = edge1.dot(h);
        
        if a > -0.00001 && a < 0.00001 {
            return None; // луч параллелен треугольнику
        }

        let f = 1.0 / a;
        let s = ray.origin - triangle.v0;
        let u = f * s.dot(h);
        
        if u < 0.0 || u > 1.0 {
            return None;
        }

        let q = s.cross(edge1);
        let v = f * ray.direction.dot(q);
        
        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        let t = f * edge2.dot(q);
        
        if t > 0.00001 {
            let hit_point = ray.origin + ray.direction * t;
            let normal = edge1.cross(edge2).normalize();
            
            return Some(HitResult {
                hit: true,
                distance: t,
                point: hit_point,
                normal,
                triangle_index: triangle_idx,
            });
        }

        None
    }
}

// WASM-привязки для батчевой обработки
#[wasm_bindgen]
pub struct RayCaster {
    bvh: BVH,
}

#[wasm_bindgen]
impl RayCaster {
    #[wasm_bindgen(constructor)]
    pub fn new(
        vertices: &[f32], // плоский массив [x1, y1, z1, x2, y2, z2, ...]
        indices: &[u32],  // массив индексов треугольников [i1, i2, i3, i4, i5, i6, ...]
    ) -> RayCaster {
        console_log!("Создание RayCaster с {} вершинами и {} индексами", vertices.len(), indices.len());
        
        let mut triangles = Vec::new();
        
        // Преобразуем плоский массив в треугольники
        for chunk in indices.chunks(3) {
            if chunk.len() == 3 {
                let i0 = chunk[0] as usize;
                let i1 = chunk[1] as usize;
                let i2 = chunk[2] as usize;
                
                let v0 = Point3::new(
                    vertices[i0 * 3],
                    vertices[i0 * 3 + 1],
                    vertices[i0 * 3 + 2],
                );
                let v1 = Point3::new(
                    vertices[i1 * 3],
                    vertices[i1 * 3 + 1],
                    vertices[i1 * 3 + 2],
                );
                let v2 = Point3::new(
                    vertices[i2 * 3],
                    vertices[i2 * 3 + 1],
                    vertices[i2 * 3 + 2],
                );
                
                
                triangles.push(Triangle { v0, v1, v2 });
            }
        }
        
        console_log!("Создано {} треугольников", triangles.len());
        
        // Вычисляем общий bounding box для отладки
        if !triangles.is_empty() {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut min_z = f32::INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            
            for triangle in &triangles {
                for vertex in &[triangle.v0, triangle.v1, triangle.v2] {
                    min_x = min_x.min(vertex.x);
                    max_x = max_x.max(vertex.x);
                    min_y = min_y.min(vertex.y);
                    max_y = max_y.max(vertex.y);
                    min_z = min_z.min(vertex.z);
                    max_z = max_z.max(vertex.z);
                }
            }
            
        console_log!("Общий bounding box: min({:.3}, {:.3}, {:.3}) max({:.3}, {:.3}, {:.3})", 
            min_x, min_y, min_z, max_x, max_y, max_z);
        
        }
        
        RayCaster {
            bvh: BVH::new(triangles),
        }
    }

    // Батчевая обработка лучей
    #[wasm_bindgen]
    pub fn cast_rays_batch(
        &self,
        ray_origins: &[f32],    // [x1, y1, z1, x2, y2, z2, ...]
        ray_directions: &[f32], // [x1, y1, z1, x2, y2, z2, ...]
    ) -> Vec<f32> {
        let ray_count = ray_origins.len() / 3;
        let mut results = Vec::with_capacity(ray_count * 6); // 6 значений на результат
        
        for i in 0..ray_count {
            let origin = Point3::new(
                ray_origins[i * 3],
                ray_origins[i * 3 + 1],
                ray_origins[i * 3 + 2],
            );
            let direction = Vector3::new(
                ray_directions[i * 3],
                ray_directions[i * 3 + 1],
                ray_directions[i * 3 + 2],
            ).normalize();
            
            let ray = Ray { origin, direction };
            
            if let Some(hit) = self.bvh.ray_intersect(&ray) {
                // [hit: f32, distance: f32, point_x: f32, point_y: f32, point_z: f32, normal_x: f32, normal_y: f32, normal_z: f32]
                results.push(1.0); // hit
                results.push(hit.distance);
                results.push(hit.point.x);
                results.push(hit.point.y);
                results.push(hit.point.z);
                results.push(hit.normal.x);
                results.push(hit.normal.y);
                results.push(hit.normal.z);
            } else {
                // Нет пересечения
                results.push(0.0); // no hit
                results.push(-1.0); // distance
                results.push(0.0); // point x
                results.push(0.0); // point y
                results.push(0.0); // point z
                results.push(0.0); // normal x
                results.push(0.0); // normal y
                results.push(0.0); // normal z
            }
        }
        
        console_log!("Обработано {} лучей", ray_count);
        results
    }

    // Одиночный ray cast для тестирования
    #[wasm_bindgen]
    pub fn cast_ray(
        &self,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
    ) -> Vec<f32> {
        let ray = Ray {
            origin: Point3::new(origin_x, origin_y, origin_z),
            direction: Vector3::new(direction_x, direction_y, direction_z).normalize(),
        };
        
        if let Some(hit) = self.bvh.ray_intersect(&ray) {
            vec![
                1.0, // hit
                hit.distance,
                hit.point.x,
                hit.point.y,
                hit.point.z,
                hit.normal.x,
                hit.normal.y,
                hit.normal.z,
            ]
        } else {
            vec![0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] // no hit
        }
    }
}

// Утилитарные функции для работы с JavaScript
#[wasm_bindgen]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

// Тестовые функции
#[wasm_bindgen]
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[wasm_bindgen]
pub fn greet(name: &str) -> String {
    format!("Привет, {}! RayCaster готов к работе!", name)
}