from flask import Flask, request, jsonify, send_from_directory, render_template_string
from ultralytics import YOLO
import os

app = Flask(__name__)

#默认配置
UPLOAD_FOLDER = "uploads"
RESULTS_FOLDER = "runs/detect"  # YOLO 预测后默认存放的目录
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 实例化 训练好的模型.
model = YOLO("runs/train/exp2/weights/best.pt")


# 主页，返回 HTML 界面
@app.route('/')
# 主页，返回 HTML 界面
@app.route('/')
def index():
    html_content = """
    
    <!DOCTYPE html>
    <html lang="zh">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>机器检测</title>
        <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/sweetalert2@11"></script>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; font-family: 'Arial', sans-serif; }
            body { background: linear-gradient(to right, #667eea, #764ba2); color: #fff; text-align: center; padding: 20px; }
            .container { background: rgba(255, 255, 255, 0.15); padding: 20px; border-radius: 12px; max-width: 500px; margin: auto; box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.2); backdrop-filter: blur(10px); }
            h2 { margin-bottom: 10px; }
            input { display: none; }
            .upload-label { display: inline-block; padding: 10px 20px; background: #ff9f43; border-radius: 8px; cursor: pointer; transition: 0.3s; font-weight: bold; }
            .upload-label:hover { background: #ff6b00; }
            .btn { background: #ff4f4f; padding: 10px 20px; border-radius: 8px; cursor: pointer; margin-top: 10px; display: inline-block; font-weight: bold; }
            .btn:hover { background: #d63434; }
            .image-container { display: flex; justify-content: center; margin-top: 20px; gap: 10px; }
            .image-container img { width: 100%; max-width: 400px; border-radius: 10px; box-shadow: 0px 2px 8px rgba(0, 0, 0, 0.2); transition: transform 0.3s; cursor: pointer; }
            .image-container img:hover { transform: scale(1.05); }
            .hidden { display: none; }
            .results { text-align: left; background: rgba(255, 255, 255, 0.2); padding: 15px; border-radius: 8px; margin-top: 15px; }
            .results ul { list-style: none; padding: 0; }
            .results li { margin-bottom: 8px; }

            /* 放大图片的样式 */
            #imageModal {
                display: none;
                position: fixed;
                z-index: 1000;
                left: 0;
                top: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0, 0, 0, 0.8);
                justify-content: center;
                align-items: center;
            }
            #imageModal img {
                max-width: 90%;
                max-height: 90%;
                object-fit: contain;
            }
            #imageModal .close {
                position: absolute;
                top: 20px;
                right: 20px;
                font-size: 30px;
                color: #fff;
                cursor: pointer;
            }
        </style>
    </head>
    <body>

    <div class="container">
        <h2>机器检测</h2>
        <label for="imageInput" class="upload-label">选择图片</label>
        <input type="file" id="imageInput">
        <div class="btn" id="uploadBtn">上传并检测</div>

        <!-- 显示选中的文件名 -->
        <div class="hidden" id="selectedFile">
            <h3>已选择文件：</h3>
            <p id="fileName"></p>
        </div>

        <!-- 上传图片和检测结果展示区域 -->
        <div class="image-container hidden">
            <div>
                <h3>上传图片</h3>
                <img id="uploadedImage" src="#" alt="上传图片" />
            </div>
            <div>
                <h3>检测结果</h3>
                <img id="processedImage" src="#" alt="检测结果" />
            </div>
        </div>

        <div class="results hidden">
            <h3>检测结果：</h3>
            <ul id="detectionList"></ul>
        </div>
    </div>

    <!-- 放大图的模态框 -->
    <div id="imageModal">
        <span class="close" id="closeModal">&times;</span>
        <img id="modalImage" src="#" alt="放大查看" />
    </div>

    <script>
    const API_BASE_URL = window.location.origin;  // 自动获取服务器地址
    
    class_names = {
    0: "人", 1: "自行车", 2: "汽车", 3: "摩托车", 4: "飞机", 5: "公交车", 6: "火车",
    7: "卡车", 8: "船", 9: "红绿灯", 10: "消防栓", 11: "停车标志", 12: "停车计时器", 13: "长椅",
    14: "鸟", 15: "猫", 16: "狗", 17: "马", 18: "羊", 19: "牛", 20: "大象", 21: "熊", 22: "斑马",
    23: "长颈鹿", 24: "背包", 25: "雨伞", 26: "手提包", 27: "领带", 28: "行李箱", 29: "飞盘",
    30: "滑雪板", 31: "单板滑雪", 32: "运动球", 33: "风筝", 34: "棒球棒", 35: "棒球手套",
    36: "滑板", 37: "冲浪板", 38: "网球拍", 39: "瓶子", 40: "酒杯", 41: "杯子", 42: "叉子",
    43: "刀", 44: "勺子", 45: "碗", 46: "香蕉", 47: "苹果", 48: "三明治", 49: "橙子", 50: "西兰花",
    51: "胡萝卜", 52: "热狗", 53: "披萨", 54: "甜甜圈", 55: "蛋糕", 56: "椅子", 57: "沙发",
    58: "盆栽植物", 59: "床", 60: "餐桌", 61: "厕所", 62: "电视", 63: "笔记本电脑", 64: "鼠标",
    65: "遥控器", 66: "键盘", 67: "手机", 68: "微波炉", 69: "烤箱", 70: "烤面包机",
    71: "水槽", 72: "冰箱", 73: "书", 74: "时钟", 75: "花瓶", 76: "剪刀", 77: "泰迪熊",
    78: "吹风机", 79: "牙刷", 80: "屏幕", 81: "网状碎裂", 82: "裂纹", 83: "后盖", 84: "W", 85: "重新"
}

    $(document).ready(function () {
        // 当选择图片时，显示文件名
        $("#imageInput").change(function () {
            const file = this.files[0];
            if (file) {
                $("#fileName").text(file.name);
                $("#selectedFile").removeClass("hidden");
            }
        });

        $("#uploadBtn").click(function () {
            let file = $("#imageInput")[0].files[0];
            if (!file) {
                Swal.fire({ icon: "warning", title: "请选择图片！" });
                return;
            }

            let formData = new FormData();
            formData.append("file", file);

            Swal.fire({ title: "正在检测...", allowOutsideClick: false, didOpen: () => { Swal.showLoading(); } });

            $.ajax({
                url: API_BASE_URL + "/detect",
                type: "POST",
                data: formData,
                processData: false,
                contentType: false,
                success: function (data) {
                    Swal.close();
                    console.log(data);  // 打印检测结果，帮助调试

                    $(".image-container").removeClass("hidden");
                    $(".results").removeClass("hidden");

                    // 显示上传的图片
                    $("#uploadedImage").attr("src", API_BASE_URL + data.upload_image);
                    // 显示检测后的结果图片
                    $("#processedImage").attr("src", API_BASE_URL + (data.different_image || data.upload_image));

                    // 显示检测结果
                    $("#detectionList").empty();
                    if (data.detections.length > 0) {
                        data.detections.forEach((detection, index) => {
                            const className = detection.class_name;  // 使用类别中文名称
                            $("#detectionList").append(`
                                <li>
                                    <strong>目标 ${index + 1}:</strong> 
                                    类别：(${class_names[detection.class]}) (ID: ${detection.class})<br>
                                    置信度：${(detection.confidence * 100).toFixed(2)}%<br>
                                    位置：${detection.bounding_box.join(", ")}
                                </li>
                                <hr>
                            `);
                        });
                    } else {
                        $("#detectionList").html("<li>未检测到目标。</li>");
                    }
                },
                error: function () {
                    Swal.close();
                    Swal.fire({ icon: "error", title: "检测失败，请重试！" });
                }
            });
        });

        // 放大图片的功能
        $("#uploadedImage, #processedImage").click(function () {
            var imageSrc = $(this).attr("src");
            $("#modalImage").attr("src", imageSrc);
            $("#imageModal").fadeIn();
        });

        // 关闭放大图模态框
        $("#closeModal").click(function () {
            $("#imageModal").fadeOut();
        });
    });
    </script>

    </body>
    </html>
    """
    return render_template_string(html_content)


@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    # 保存上传的文件
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # 进行目标检测
    results = model.predict(source=file_path, save=True, project=RESULTS_FOLDER)

    # 提取检测结果
    detection_data = {
        "upload_image": f"/uploads/{file.filename}",
        "detections": []
    }

    for box in results[0].boxes:
        detection_data["detections"].append({
            "class": int(box.cls.item()),
            "class_name": model.names[int(box.cls.item())],
            "confidence": float(box.conf.item()),
            "bounding_box": box.xyxy.tolist()[0]
        })

    # 获取 YOLO 预测结果的图片路径
    save_dir = results[0].save_dir
    file_name = file.filename = file.filename.replace("jpeg", "jpg").replace("png", "jpg")
    result_image_path = os.path.join(save_dir, file_name)

    if os.path.exists(result_image_path):
        detection_data["different_image"] = "/results/" + str(save_dir).split("/")[-1] + "/" + file_name

    return jsonify(detection_data)


# 访问上传的原始文件
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# 访问 YOLO 处理后的结果图片
@app.route('/results/<ss>/<filename>')
def get_result_file(ss, filename):
    print(ss, filename)
    result_path = os.path.join(RESULTS_FOLDER, ss)  # YOLO 默认存储预测图片的文件夹
    return send_from_directory(result_path, filename)


#执行任务
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=80)
