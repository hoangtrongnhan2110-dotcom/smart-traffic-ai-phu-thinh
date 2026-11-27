# SMART TRAFFIC AI – Công an xã Phú Thịnh

Prototype web v0.2 (frontend demo).

## Chạy thử
- Mở `index.html` bằng Chrome hoặc Edge.
- Vào **Video AI Testing**, chọn camera và một video MP4.
- Video được phát trực tiếp từ máy tính trong trình duyệt; bản demo không tải video lên server.
- Nút phân tích chỉ tạo bản ghi mô phỏng; không chạy mô hình ANPR/Helmet AI thật.

## Trạng thái
- Có: giao diện responsive, điều hướng, chọn/phát video, danh sách camera mẫu, tạo bản ghi demo, xuất CSV demo.
- Chưa có: backend, đăng nhập, phân quyền thực tế, lưu DB, lưu trữ video server, kết nối Dahua, mô hình AI thật, xác minh vi phạm.

## Triển khai Vercel
Import repository này vào Vercel. Framework Preset: Other; Root Directory: ./; Build Command: để trống; Output Directory: ./.

## Bảo mật
Repository hiện đang Public. Không commit video, thông tin camera thật, địa chỉ IP, mật khẩu, dữ liệu cá nhân hoặc bằng chứng nghiệp vụ. Chuyển repository sang Private trước khi thêm cấu hình nội bộ.
