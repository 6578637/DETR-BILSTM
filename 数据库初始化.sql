-- 基于DETR-BiLSTM的交通事故判定系统Web端数据库初始化脚本
-- 数据库名称：accident
-- 用户名：accident
-- 密码：accident
-- Root密码：123456

-- 1. 创建数据库
CREATE DATABASE IF NOT EXISTS accident 
CHARACTER SET utf8mb4 
COLLATE utf8mb4_unicode_ci;

-- 2. 创建用户并授权
CREATE USER IF NOT EXISTS 'accident'@'localhost' IDENTIFIED BY 'accident';
GRANT ALL PRIVILEGES ON accident.* TO 'accident'@'localhost';
FLUSH PRIVILEGES;

-- 3. 使用数据库
USE accident;

-- 4. 创建用户表
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    email VARCHAR(100) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    avatar_url VARCHAR(255) DEFAULT NULL,
    role ENUM('user', 'admin') DEFAULT 'user',
    is_active BOOLEAN DEFAULT TRUE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_username (username),
    INDEX idx_email (email),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 5. 创建视频检测任务表
CREATE TABLE IF NOT EXISTS detection_tasks (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    original_filepath VARCHAR(500) NOT NULL,
    processed_filepath VARCHAR(500) DEFAULT NULL,
    file_size BIGINT NOT NULL,
    duration FLOAT DEFAULT NULL,
    selected_model_id INT DEFAULT NULL,
    selected_model_name VARCHAR(100) DEFAULT NULL,
    status ENUM('pending', 'processing', 'completed', 'failed') DEFAULT 'pending',
    detection_result JSON DEFAULT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    started_at DATETIME DEFAULT NULL,
    completed_at DATETIME DEFAULT NULL,
    error_message TEXT DEFAULT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (selected_model_id) REFERENCES model_management(id) ON DELETE SET NULL,
    INDEX idx_user_id (user_id),
    INDEX idx_status (status),
    INDEX idx_selected_model_id (selected_model_id),
    INDEX idx_created_at (created_at),
    INDEX idx_completed_at (completed_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 6. 创建检测历史表
CREATE TABLE IF NOT EXISTS detection_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    task_id INT NOT NULL,
    user_id INT NOT NULL,
    action VARCHAR(50) NOT NULL,
    details JSON DEFAULT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (task_id) REFERENCES detection_tasks(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_task_id (task_id),
    INDEX idx_user_id (user_id),
    INDEX idx_action (action),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 7. 创建系统配置表（可选）
CREATE TABLE IF NOT EXISTS system_config (
    id INT AUTO_INCREMENT PRIMARY KEY,
    config_key VARCHAR(100) NOT NULL UNIQUE,
    config_value TEXT NOT NULL,
    description VARCHAR(255) DEFAULT NULL,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_config_key (config_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 8. 创建模型管理表（可选）
CREATE TABLE IF NOT EXISTS model_management (
    id INT AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    model_path VARCHAR(500) NOT NULL,
    model_type ENUM('detection', 'classification') NOT NULL,
    is_active BOOLEAN DEFAULT FALSE,
    version VARCHAR(50) NOT NULL,
    description TEXT DEFAULT NULL,
    accuracy FLOAT DEFAULT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_model_name (model_name),
    INDEX idx_model_type (model_type),
    INDEX idx_is_active (is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 9. 插入默认管理员用户（密码：admin123，使用bcrypt加密）
-- 注意：实际密码应该在前端或应用层进行bcrypt加密
INSERT INTO users (username, email, password_hash, role) VALUES
('admin', 'admin@accident.com', '$2b$12$LQv3c1yqBWVHxkd0g6.7AeYlM7tTw8tZfJN9p6nY6p9vLm1XrL8K2', 'admin')
ON DUPLICATE KEY UPDATE 
    email = VALUES(email),
    password_hash = VALUES(password_hash),
    role = VALUES(role);

-- 10. 插入默认系统配置
INSERT INTO system_config (config_key, config_value, description) VALUES
('max_upload_size', '524288000', '最大上传文件大小（字节）'),
('allowed_video_formats', 'mp4,mov,avi,mkv', '允许的视频格式'),
('max_concurrent_tasks', '5', '最大并发处理任务数'),
('default_model', 'DETRX.pt', '默认检测模型'),
('retention_days', '30', '文件保留天数'),
('site_name', '基于Transform的目标跟踪与违规检测系统', '网站名称'),
('site_description', '基于Transform的目标跟踪与违规检测系统', '网站描述')
ON DUPLICATE KEY UPDATE 
    config_value = VALUES(config_value),
    description = VALUES(description);

-- 11. 插入默认模型配置
INSERT INTO model_management (model_name, model_path, model_type, is_active, version, description) VALUES
('DETRX', '../../tempmodel/DETRX.pt', 'detection', TRUE, '1.0', 'DETR目标检测模型 - 默认推荐'),
('YOLO11m', '../../tempmodel/yolo11m.pt', 'detection', TRUE, '1.0', 'YOLO目标检测模型 - 快速检测'),
('YOLO11n', '../../tempmodel/yolo11n.pt', 'detection', TRUE, '1.0', 'YOLO轻量级模型 - 低资源消耗'),
('YOLOv8n', '../../tempmodel/yolov8n.pt', 'detection', TRUE, '1.0', 'YOLOv8轻量级模型'),
('BiLSTM', '../../tempmodel/best_Bi_LSTM_model.pth', 'classification', TRUE, '1.0', 'BiLSTM行为分类模型 - 必须使用')
ON DUPLICATE KEY UPDATE 
    model_path = VALUES(model_path),
    model_type = VALUES(model_type),
    is_active = VALUES(is_active),
    version = VALUES(version),
    description = VALUES(description);

-- 12. 创建存储过程：获取用户统计信息
DELIMITER //
CREATE PROCEDURE GetUserStats(IN user_id INT)
BEGIN
    SELECT 
        u.username,
        u.email,
        u.role,
        u.created_at,
        COUNT(DISTINCT dt.id) AS total_tasks,
        COUNT(DISTINCT CASE WHEN dt.status = 'completed' THEN dt.id END) AS completed_tasks,
        COUNT(DISTINCT CASE WHEN dt.status = 'processing' THEN dt.id END) AS processing_tasks,
        COUNT(DISTINCT CASE WHEN dt.status = 'pending' THEN dt.id END) AS pending_tasks,
        COUNT(DISTINCT CASE WHEN dt.status = 'failed' THEN dt.id END) AS failed_tasks,
        COALESCE(SUM(dt.file_size), 0) AS total_upload_size,
        COALESCE(AVG(
            CASE 
                WHEN dt.status = 'completed' AND dt.detection_result IS NOT NULL 
                THEN JSON_EXTRACT(dt.detection_result, '$.processing_time')
            END
        ), 0) AS avg_processing_time
    FROM users u
    LEFT JOIN detection_tasks dt ON u.id = dt.user_id
    WHERE u.id = user_id
    GROUP BY u.id;
END //
DELIMITER ;

-- 13. 创建存储过程：获取系统统计信息
DELIMITER //
CREATE PROCEDURE GetSystemStats()
BEGIN
    -- 用户统计
    SELECT 
        COUNT(*) AS total_users,
        COUNT(CASE WHEN role = 'admin' THEN 1 END) AS admin_users,
        COUNT(CASE WHEN role = 'user' THEN 1 END) AS regular_users,
        COUNT(CASE WHEN is_active = TRUE THEN 1 END) AS active_users,
        COUNT(CASE WHEN is_active = FALSE THEN 1 END) AS inactive_users
    FROM users;
    
    -- 任务统计
    SELECT 
        COUNT(*) AS total_tasks,
        COUNT(CASE WHEN status = 'completed' THEN 1 END) AS completed_tasks,
        COUNT(CASE WHEN status = 'processing' THEN 1 END) AS processing_tasks,
        COUNT(CASE WHEN status = 'pending' THEN 1 END) AS pending_tasks,
        COUNT(CASE WHEN status = 'failed' THEN 1 END) AS failed_tasks,
        COALESCE(SUM(file_size), 0) AS total_storage_used,
        COALESCE(AVG(
            CASE 
                WHEN status = 'completed' AND detection_result IS NOT NULL 
                THEN JSON_EXTRACT(detection_result, '$.processing_time')
            END
        ), 0) AS avg_processing_time
    FROM detection_tasks;
    
    -- 今日统计
    SELECT 
        COUNT(*) AS today_tasks,
        COUNT(CASE WHEN status = 'completed' THEN 1 END) AS today_completed,
        COUNT(CASE WHEN status = 'processing' THEN 1 END) AS today_processing,
        COALESCE(SUM(file_size), 0) AS today_storage
    FROM detection_tasks
    WHERE DATE(created_at) = CURDATE();
END //
DELIMITER ;

-- 14. 创建视图：用户任务视图
CREATE VIEW user_tasks_view AS
SELECT 
    dt.id AS task_id,
    dt.user_id,
    u.username,
    u.email,
    dt.original_filename,
    dt.file_size,
    dt.duration,
    dt.selected_model_name,
    dt.status,
    dt.created_at AS upload_time,
    dt.started_at AS process_start_time,
    dt.completed_at AS process_end_time,
    CASE 
        WHEN dt.status = 'completed' AND dt.detection_result IS NOT NULL 
        THEN JSON_EXTRACT(dt.detection_result, '$.vehicle_count')
        ELSE NULL
    END AS vehicle_count,
    CASE 
        WHEN dt.status = 'completed' AND dt.detection_result IS NOT NULL 
        THEN JSON_EXTRACT(dt.detection_result, '$.abnormal_vehicle_count')
        ELSE NULL
    END AS abnormal_vehicle_count,
    CASE 
        WHEN dt.status = 'completed' AND dt.detection_result IS NOT NULL 
        THEN JSON_EXTRACT(dt.detection_result, '$.processing_time')
        ELSE NULL
    END AS processing_time,
    CASE 
        WHEN dt.status = 'completed' AND dt.detection_result IS NOT NULL 
        THEN JSON_EXTRACT(dt.detection_result, '$.detection_model')
        ELSE NULL
    END AS detection_model_used
FROM detection_tasks dt
JOIN users u ON dt.user_id = u.id
ORDER BY dt.created_at DESC;

-- 15. 创建视图：活跃用户视图
CREATE VIEW active_users_view AS
SELECT 
    u.id,
    u.username,
    u.email,
    u.role,
    u.created_at AS registration_date,
    COUNT(dt.id) AS total_tasks,
    MAX(dt.created_at) AS last_activity,
    COALESCE(SUM(dt.file_size), 0) AS total_upload_size
FROM users u
LEFT JOIN detection_tasks dt ON u.id = dt.user_id
WHERE u.is_active = TRUE
GROUP BY u.id
ORDER BY last_activity DESC;

-- 16. 创建触发器：自动更新任务状态时间
DELIMITER //
CREATE TRIGGER before_detection_tasks_update
BEFORE UPDATE ON detection_tasks
FOR EACH ROW
BEGIN
    IF NEW.status = 'processing' AND OLD.status != 'processing' THEN
        SET NEW.started_at = NOW();
    ELSEIF NEW.status = 'completed' AND OLD.status != 'completed' THEN
        SET NEW.completed_at = NOW();
    END IF;
END //
DELIMITER ;

-- 17. 创建触发器：记录检测历史
DELIMITER //
CREATE TRIGGER after_detection_tasks_update
AFTER UPDATE ON detection_tasks
FOR EACH ROW
BEGIN
    IF NEW.status != OLD.status THEN
        INSERT INTO detection_history (task_id, user_id, action, details)
        VALUES (
            NEW.id,
            NEW.user_id,
            'status_change',
            JSON_OBJECT(
                'old_status', OLD.status,
                'new_status', NEW.status,
                'changed_at', NOW()
            )
        );
    END IF;
    
    -- 记录模型选择变化
    IF NEW.selected_model_id != OLD.selected_model_id OR NEW.selected_model_name != OLD.selected_model_name THEN
        INSERT INTO detection_history (task_id, user_id, action, details)
        VALUES (
            NEW.id,
            NEW.user_id,
            'model_change',
            JSON_OBJECT(
                'old_model_id', OLD.selected_model_id,
                'new_model_id', NEW.selected_model_id,
                'old_model_name', OLD.selected_model_name,
                'new_model_name', NEW.selected_model_name,
                'changed_at', NOW()
            )
        );
    END IF;
END //
DELIMITER ;

-- 18. 创建事件：清理过期数据（每天凌晨3点执行）
DELIMITER //
CREATE EVENT IF NOT EXISTS cleanup_old_data
ON SCHEDULE EVERY 1 DAY
STARTS TIMESTAMP(CURRENT_DATE, '03:00:00')
DO
BEGIN
    -- 删除30天前的失败任务记录
    DELETE FROM detection_tasks 
    WHERE status = 'failed' 
    AND created_at < DATE_SUB(NOW(), INTERVAL 30 DAY);
    
    -- 删除30天前的历史记录
    DELETE FROM detection_history 
    WHERE created_at < DATE_SUB(NOW(), INTERVAL 30 DAY);
    
    -- 更新非活跃用户状态（90天无活动）
    UPDATE users u
    SET u.is_active = FALSE
    WHERE u.is_active = TRUE
    AND u.role = 'user'
    AND u.created_at < DATE_SUB(NOW(), INTERVAL 90 DAY)
    AND u.id NOT IN (
        SELECT DISTINCT user_id 
        FROM detection_tasks 
        WHERE created_at > DATE_SUB(NOW(), INTERVAL 90 DAY)
    );
    
    -- 清理过期的处理视频文件（通过应用层逻辑实现，这里只记录日志）
    INSERT INTO detection_history (task_id, user_id, action, details)
    SELECT 
        dt.id,
        dt.user_id,
        'cleanup_notice',
        JSON_OBJECT(
            'task_id', dt.id,
            'filename', dt.original_filename,
            'cleanup_time', NOW(),
            'reason', '定期清理过期数据'
        )
    FROM detection_tasks dt
    WHERE dt.status = 'failed' 
    AND dt.created_at < DATE_SUB(NOW(), INTERVAL 30 DAY);
END //
DELIMITER ;

-- 19. 创建存储过程：获取可用模型列表
DELIMITER //
CREATE PROCEDURE GetAvailableModels(IN model_type VARCHAR(20))
BEGIN
    IF model_type IS NULL OR model_type = '' THEN
        SELECT 
            id,
            model_name,
            model_path,
            model_type,
            is_active,
            version,
            description,
            accuracy,
            created_at,
            updated_at
        FROM model_management
        WHERE is_active = TRUE
        ORDER BY 
            CASE model_type 
                WHEN 'detection' THEN 1
                WHEN 'classification' THEN 2
                ELSE 3
            END,
            model_name;
    ELSE
        SELECT 
            id,
            model_name,
            model_path,
            model_type,
            is_active,
            version,
            description,
            accuracy,
            created_at,
            updated_at
        FROM model_management
        WHERE is_active = TRUE 
        AND model_type = model_type
        ORDER BY model_name;
    END IF;
END //
DELIMITER ;

-- 20. 创建存储过程：更新检测结果
DELIMITER //
CREATE PROCEDURE UpdateDetectionResult(
    IN task_id INT,
    IN status_val VARCHAR(20),
    IN processed_path VARCHAR(500),
    IN result_json JSON,
    IN error_msg TEXT
)
BEGIN
    UPDATE detection_tasks
    SET 
        status = status_val,
        processed_filepath = COALESCE(processed_path, processed_filepath),
        detection_result = COALESCE(result_json, detection_result),
        error_message = COALESCE(error_msg, error_message),
        completed_at = CASE WHEN status_val = 'completed' THEN NOW() ELSE completed_at END
    WHERE id = task_id;
    
    -- 记录更新历史
    INSERT INTO detection_history (task_id, user_id, action, details)
    SELECT 
        task_id,
        user_id,
        'result_update',
        JSON_OBJECT(
            'status', status_val,
            'processed_filepath', processed_path,
            'update_time', NOW()
        )
    FROM detection_tasks
    WHERE id = task_id;
END //
DELIMITER ;

-- 21. 显示表结构信息
SELECT 
    TABLE_NAME AS '表名',
    TABLE_ROWS AS '行数',
    DATA_LENGTH AS '数据大小(字节)',
    INDEX_LENGTH AS '索引大小(字节)',
    CREATE_TIME AS '创建时间',
    UPDATE_TIME AS '更新时间'
FROM information_schema.TABLES 
WHERE TABLE_SCHEMA = 'accident'
ORDER BY TABLE_NAME;

-- 22. 显示数据库使用情况
SELECT 
    'accident' AS '数据库',
    SUM(DATA_LENGTH + INDEX_LENGTH) AS '总大小(字节)',
    ROUND(SUM(DATA_LENGTH + INDEX_LENGTH) / 1024 / 1024, 2) AS '总大小(MB)'
FROM information_schema.TABLES 
WHERE TABLE_SCHEMA = 'accident';

-- 23. 测试数据：模拟用户选择模型进行检测
INSERT INTO users (username, email, password_hash, role) VALUES
('testuser', 'test@accident.com', '$2b$12$LQv3c1yqBWVHxkd0g6.7AeYlM7tTw8tZfJN9p6nY6p9vLm1XrL8K2', 'user')
ON DUPLICATE KEY UPDATE 
    email = VALUES(email),
    password_hash = VALUES(password_hash);

-- 获取测试用户ID和模型ID
SET @test_user_id = (SELECT id FROM users WHERE username = 'testuser');
SET @detrx_model_id = (SELECT id FROM model_management WHERE model_name = 'DETRX');
SET @yolo_model_id = (SELECT id FROM model_management WHERE model_name = 'YOLO11m');

-- 执行说明：
-- 1. 使用MySQL root用户登录：mysql -u root -p123456
-- 2. 执行此脚本：mysql -u root -p123456 < 数据库初始化.sql
-- 3. 或者进入MySQL后执行：source 数据库初始化.sql
-- 4. 验证数据库创建：mysql -u accident -paccident -D accident

-- 注意：生产环境中请修改默认密码，并确保数据库安全配置
