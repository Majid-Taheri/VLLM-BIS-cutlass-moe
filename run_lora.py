from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(model="/home/ubuntu/models/Qwen3-32B", 
          enable_lora=True, 
          max_loras=1,
          tensor_parallel_size=4, 
          enforce_eager=False,
          max_num_batched_tokens=16384,
          max_model_len=16384,
          max_lora_rank=32,
          speculative_config={
                "model": "/home/ubuntu/models/eagles/qwen3-32b-fp8-eagle2",
                "draft_tensor_parallel_size": 1,
                "num_speculative_tokens": 5,
                "method": "eagle",
            },
        )

sampling_params = SamplingParams(
    temperature=0,
    max_tokens=256,
    # stop=["[/assistant]"]
)

prompts = [
    """You are an expert database architect and SQL developer. A client has approached you with the following complex business scenario that requires a comprehensive database design and query solution.

The client operates a global e-commerce platform that sells electronics, clothing, home goods, and digital products across 45 countries. They currently process approximately 2.3 million orders per day, with peak traffic during holiday seasons reaching up to 8 million orders per day. Their existing database infrastructure is struggling to handle the load, and they need a complete redesign.

Here are the specific requirements:

1. Product Catalog Management: The platform hosts over 15 million unique products from 200,000 different sellers. Each product can have multiple variants (size, color, configuration), and each variant has its own inventory tracking, pricing (which varies by region and currency), and shipping dimensions. Products also have hierarchical categories up to 6 levels deep, and each product can belong to multiple category paths.

2. Order Processing Pipeline: Orders go through a complex lifecycle including: cart creation, checkout initiation, payment authorization, fraud screening, payment capture, warehouse assignment, picking, packing, shipping label generation, carrier handoff, in-transit tracking updates, delivery confirmation, and potential return processing. Each state transition must be logged with timestamps, the actor who triggered it, and any associated metadata. Orders can contain items from multiple sellers, requiring automatic splitting into sub-orders for fulfillment.

3. Customer Data and Personalization: The system must maintain detailed customer profiles including purchase history, browsing behavior summaries, wishlist items, saved payment methods (tokenized), shipping addresses (customers can have up to 20 saved addresses), communication preferences across email, SMS, and push notifications, loyalty program tier status and points balance, and customer service interaction history.

4. Seller Analytics Dashboard: Sellers need real-time access to their sales metrics including gross merchandise value, net revenue after fees and returns, conversion rates by product and category, inventory turnover rates, customer satisfaction scores derived from reviews and return rates, and comparative performance against category benchmarks. These analytics must be queryable across custom date ranges with granularity down to the hour.

5. Search and Recommendation Engine Support: The database must efficiently support full-text search across product titles, descriptions, and reviews in 12 languages. It must also store and serve precomputed recommendation vectors (128-dimensional float arrays) for collaborative filtering, as well as maintain real-time trending product scores that update every 15 minutes based on view counts, add-to-cart rates, and purchase velocity.

6. Compliance and Audit Requirements: All personally identifiable information must be encrypted at rest with support for region-specific encryption keys to comply with GDPR, CCPA, and other regional data protection regulations. The system must support right-to-erasure requests that can be executed within 72 hours while maintaining referential integrity of anonymized transaction records. Complete audit trails must be maintained for all data modifications with a retention period of 7 years.

Given these requirements, please design the database schema with appropriate tables, relationships, indexes, and partitioning strategies. Then write optimized SQL queries for the following operations:

A. Retrieve the top 50 best-selling products in each category for the last 30 days, including their revenue, units sold, average rating, and seller information, with results paginated and sorted by revenue descending.

B. Generate a monthly financial reconciliation report for a specific seller that includes gross sales, platform fees, shipping costs, refunds processed, taxes collected, and net payout amount, broken down by product category and region.

C. Identify customers who are at risk of churning based on declining purchase frequency, decreasing average order value over the last 6 months, and increasing browse-to-purchase ratio, ranked by their historical lifetime value.

Please provide your complete solution with explanations for your design decisions:""",
]
lora_path = "/home/ubuntu/models/loras/Qwen3-32B-Lora/lora_adapter"
outputs = llm.generate(
    prompts,
    sampling_params,
    lora_request=LoRARequest("sql_adapter", 1, lora_path)
)
print(outputs[0].outputs[0].text)