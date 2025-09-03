import csv
import random
import time
import re
import os
from rouge import Rouge
from openai import OpenAI
import json
from typing import List, Optional

class SelfInstructDataGenerator:
    def __init__(self, 
                 min_length: int = 100, 
                 max_length: int = 512, 
                 rouge_threshold: float = 0.7,
                 num_examples: int = 3):
        self.min_length = min_length
        self.max_length = max_length
        self.rouge_threshold = rouge_threshold
        self.num_examples = num_examples
        self.rouge = Rouge()
        
    def extract_questions_from_csv(self, csv_file: str) -> List[str]:
        """从CSV文件中提取问题"""
        seed_data = []
        
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter='\t')
                
                for row in reader:
                    if len(row) >= 3:
                        full_text = row[2]
                        
                        question_start = full_text.find("问题：")
                        
                        if question_start != -1:
                            question = full_text[question_start + 3:].strip()
                            if self.is_valid_length(question):
                                seed_data.append(question)
                        else:
                            if self.is_valid_length(full_text.strip()):
                                seed_data.append(full_text.strip())
        except Exception as e:
            print(f"[错误] 读取CSV文件时发生错误: {e}")
            
        return seed_data
    
    def is_valid_length(self, text: str) -> bool:
        """检查文本长度是否在有效范围内"""
        return self.min_length <= len(text) <= self.max_length
    
    def calculate_rouge_l(self, text1: str, text2: str) -> float:
        """计算两个文本之间的ROUGE-L分数"""
        try:
            # 移除特殊字符，只保留中文、英文、数字和基本标点
            def clean_text(text):
                # 替换\n为空格，便于rouge计算
                text = text.replace('\\n', ' ').replace('\n', ' ')
                return re.sub(r'[^\u4e00-\u9fff\w\s.,!?;:()%+-]', '', text)
            
            clean_text1 = clean_text(text1)
            clean_text2 = clean_text(text2)
            
            if not clean_text1.strip() or not clean_text2.strip():
                return 0.0
                
            scores = self.rouge.get_scores(clean_text1, clean_text2)
            return scores[0]['rouge-l']['f']
        except Exception as e:
            print(f"[警告] ROUGE-L计算出错: {e}")
            return 0.0
    
    def is_duplicate(self, new_question: str, existing_questions: List[str]) -> bool:
        """检查新问题是否与现有问题重复"""
        for existing in existing_questions:
            rouge_score = self.calculate_rouge_l(new_question, existing)
            if rouge_score >= self.rouge_threshold:
                print(f"[去重] 发现重复内容，ROUGE-L: {rouge_score:.3f}")
                return True
        return False
    
    def create_prompt(self, examples: List[str]) -> str:
        """根据随机抽取的示例，构建高质量的Prompt"""
        formatted_examples = ""
        for i, q in enumerate(examples):
            formatted_examples += f"--- 示例问题 {i+1} ---\n{q}\n\n"

        prompt = f"""
你是一位顶级的金融与会计领域的出题专家，精通CPA、CFA等专业考试的命题规律。你的任务是根据我提供的几个示例，创作一个高质量的金融领域问题。

请严格遵守以下所有要求：
1.  **问题类型**: 创作一道金融领域常见的问题。问题应围绕会计、税法、公司金融、投资学等核心主题。
2.  **包含上下文**: 问题描述中必须包含解决问题所需的全部额外信息，如背景知识、关键概念定义、计算规则、具体数据（如利率、税率、金额、日期等）。确保问题本身是自包含的。
3.  **唯一确定答案**: 问题必须有且仅有一个逻辑上或计算上明确的、唯一的正确答案。答案不能模棱两可。
4.  **难度适中**: 问题的难度应设计为金融专业学生或从业者需要思考和计算才能解决，但不是无法解答的难题。
5.  **原创性**: 生成的问题必与我提供的示例在主题、数字或逻辑上有所不同，但风格和难度保持一致。不要直接复制或简单改写示例。
6.  **分隔符**: 在四个选项结束后，另起一行，使用 `####` 作为唯一的分隔符。在 `####` 之后，另起一行，只写出正确答案的字母和解析。
7.  **【最重要】输出格式**:
    - 从问题描述到最后一个选项的全部内容，必须合并成一个**单行字符串**。
    - 所有的换行必须用显式的 `\\n` 字符来表示。
    - **绝对不要**包含任何Markdown标记（如 `**` 或 `---`）或任何多余的说明性文字（如"好的，这是一个..."或"问题描述"）。直接开始输出问题正文。

以下是一些符合要求的示例，请学习它们的风格和结构：

{formatted_examples}

现在，请根据以上所有要求，创作一个全新的问题。问题长度应控制在{self.min_length}到{self.max_length}个字符之间。
"""
        return prompt

    def parse_llm_output(self, response: str) -> Optional[str]:
        """从模型的完整输出中解析出问题部分"""
        if '####' not in response:
            print("[警告] 模型输出格式不正确，缺少 '####' 分隔符。")
            return None
        
        question_part = response.split('####')[0]
        return question_part

    def clean_and_format_question(self, text: str) -> Optional[str]:
        """对提取出的问题文本进行清洗和格式化"""
        # 移除前导说明性文字
        text = re.sub(r'^\s*.*?(问题描述|题目：|以下是|为你创作)\s*', '', text, count=1, flags=re.IGNORECASE)
        
        # 移除Markdown标记
        text = text.replace('**', '')
        
        # 按行分割并去除空白
        lines = [line.strip() for line in text.splitlines()]
        non_empty_lines = [line for line in lines if line]
        
        if not non_empty_lines:
            print("[警告] 清洗后没有有效内容。")
            return None

        # 连接成单行字符串
        final_question = r'\n'.join(non_empty_lines)
        
        # 验证问题格式和长度
        if not self.is_valid_length(final_question):
            print(f"[警告] 问题长度不符合要求: {len(final_question)} 字符")
            return None
            
        if not any(opt in final_question for opt in ['A.', 'B.', 'C.', 'D.']):
            print("[警告] 问题缺少选项格式")
            return None
            
        return final_question

    def call_llm_api(self, prompt: str) -> Optional[str]:
        """调用大模型API - 需要实现具体的API调用逻辑"""
        # 这里需要替换为你的具体API调用函数
        # 例如：return your_api_function(prompt)
        
        # 临时占位符 - 请替换为实际的API调用
        try:
            os.environ['OPENAI_API_KEY'] = ""
            client = OpenAI(base_url="http://v2.open.venus.oa.com/llmproxy")
            response = client.chat.completions.create(
            model="deepseek-v3-local-II",
            temperature=1.2,
            messages=[{"role": "user", "content": prompt}]
            )
            result = {
                'content': '',
                'reasoning': ''
            }
            
            if hasattr(response, 'choices'):
                for choice in response.choices:
                    if hasattr(choice, 'message'):
                        result['content'] = getattr(choice.message, 'content', '')
                        result['reasoning'] = getattr(choice.message, 'reasoning_content', '')
            
            return result['content']
        except Exception as e:
            print(f"[错误] API调用失败: {e}")
            return None

    def save_progress(self, filename: str, all_questions: List[str]):
        """保存当前进度到JSON文件"""
        progress_file = filename.replace('.csv', '_progress.json')
        try:
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'total_questions': len(all_questions),
                    'questions': all_questions
                }, f, ensure_ascii=False, indent=2)
            print(f"[进度保存] 已保存到 {progress_file}")
        except Exception as e:
            print(f"[错误] 保存进度失败: {e}")

    def load_progress(self, filename: str) -> List[str]:
        """从JSON文件加载之前的进度"""
        progress_file = filename.replace('.csv', '_progress.json')
        if os.path.exists(progress_file):
            try:
                with open(progress_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    print(f"[进度恢复] 从 {progress_file} 恢复了 {len(data['questions'])} 条问题")
                    return data['questions']
            except Exception as e:
                print(f"[错误] 加载进度失败: {e}")
        return []

    def generate_questions(self, 
                          csv_file: str, 
                          num_questions_to_generate: int,
                          output_filename: str = "self-instruct-output.csv",
                          save_interval: int = 50):
        """主要的问题生成函数"""
        
        print("=" * 60)
        print("🚀 Self-Instruct 数据生成器启动")
        print("=" * 60)
        
        # 初始化数据
        seed_data = self.extract_questions_from_csv(csv_file)
        if not seed_data:
            print("[错误] 没有找到有效的种子数据")
            return
            
        # 尝试恢复之前的进度
        all_questions = self.load_progress(output_filename)
        if not all_questions:
            all_questions = list(seed_data)
            
        generated_questions = []
        failed_attempts = 0
        max_failed_attempts = 10
        
        print(f"📊 初始状态:")
        print(f"   - 种子问题: {len(seed_data)} 条")
        print(f"   - 当前问题池: {len(all_questions)} 条")
        print(f"   - 目标生成: {num_questions_to_generate} 条")
        print(f"   - 长度范围: {self.min_length}-{self.max_length} 字符")
        print(f"   - ROUGE-L阈值: {self.rouge_threshold}")
        
        # 打开输出文件
        try:
            with open(output_filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f, delimiter='\t', quoting=csv.QUOTE_MINIMAL)
                
                # 写入现有问题
                for i, question_text in enumerate(all_questions):
                    writer.writerow([i, i, question_text])
                f.flush()
                
                print(f"\n🔄 开始生成循环...")
                
                # 生成循环
                while len(generated_questions) < num_questions_to_generate:
                    current_attempt = len(generated_questions) + 1
                    print(f"\n--- 第 {current_attempt} 次尝试 ---")
                    
                    # 随机选择示例
                    if len(all_questions) >= self.num_examples:
                        examples = random.sample(all_questions, self.num_examples)
                    else:
                        examples = all_questions
                        
                    # 创建prompt并调用API
                    prompt = self.create_prompt(examples)
                    llm_response = self.call_llm_api(prompt)
                    
                    if not llm_response:
                        failed_attempts += 1
                        print(f"[失败] API调用失败 ({failed_attempts}/{max_failed_attempts})")
                        if failed_attempts >= max_failed_attempts:
                            print("[错误] 连续失败次数过多，停止生成")
                            break
                        time.sleep(2)
                        continue
                    
                    # 解析和清洗
                    raw_question = self.parse_llm_output(llm_response)
                    if not raw_question:
                        failed_attempts += 1
                        continue
                        
                    cleaned_question = self.clean_and_format_question(raw_question)
                    if not cleaned_question:
                        failed_attempts += 1
                        continue
                    
                    # 去重检查
                    if self.is_duplicate(cleaned_question, all_questions):
                        print("[跳过] 检测到重复内容")
                        failed_attempts += 1
                        continue
                    
                    # 成功生成
                    failed_attempts = 0  # 重置失败计数
                    generated_questions.append(cleaned_question)
                    all_questions.append(cleaned_question)
                    
                    # 写入文件
                    current_id = len(all_questions) - 1
                    writer.writerow([current_id, current_id, cleaned_question])
                    f.flush()
                    
                    print(f"✅ 成功生成 {len(generated_questions)}/{num_questions_to_generate}")
                    print(f"   问题池总量: {len(all_questions)}")
                    print(f"   问题长度: {len(cleaned_question)} 字符")
                    
                    # 定期保存进度
                    if len(generated_questions) % save_interval == 0:
                        self.save_progress(output_filename, all_questions)
                    
                    # 显示预览
                    if len(generated_questions) <= 3:
                        preview = cleaned_question.replace('\\n', ' ')[:100]
                        print(f"   预览: {preview}...")
                    
                    time.sleep(1)  # 避免API限流
        
        except Exception as e:
            print(f"[错误] 文件操作异常: {e}")
            # 保存当前进度
            self.save_progress(output_filename, all_questions)
        
        # 最终保存
        self.save_progress(output_filename, all_questions)
        
        print("\n" + "=" * 60)
        print("🎉 生成完成!")
        print(f"📈 统计信息:")
        print(f"   - 新生成问题: {len(generated_questions)} 条")
        print(f"   - 问题池总量: {len(all_questions)} 条")
        print(f"   - 输出文件: {output_filename}")
        print("=" * 60)


def main():
    """主函数"""
    # 配置参数
    config = {
        'min_length': 100,          # 最小长度
        'max_length': 512,          # 最大长度  
        'rouge_threshold': 0.7,     # ROUGE-L去重阈值
        'num_examples': 3,          # 上下文示例数量
    }
    
    # 创建生成器
    generator = SelfInstructDataGenerator(**config)
    
    # 开始生成
    generator.generate_questions(
        csv_file="input.csv",                    # 输入文件
        num_questions_to_generate=2000,          # 目标生成数量
        output_filename="self-instruct3.csv", # 输出文件
        save_interval=50                         # 保存间隔
    )

if __name__ == "__main__":
    main()
